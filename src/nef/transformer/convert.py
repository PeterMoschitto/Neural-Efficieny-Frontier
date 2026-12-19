"""FFN prune, head prune, explicit FFN factors, INT8 dequant/scaled, and recovery."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nef.convert.int8 import quantize_matrix
from nef.transformer.ffn import (
    FFNParameters,
    assert_no_gelu_between_paired_factors,
    dense_ffn,
    factor_ffn,
)
from nef.transformer.int8 import TransformerInt8, dequantize_transformer, quantize_transformer
from nef.transformer.model import (
    BlockParameters,
    D_HEAD,
    N_HEADS,
    TransformerParameters,
    backward,
    block_n_heads,
    forward,
    parameter_list,
    parameters_from_list,
)
from nef.transformer.optim import ListAdam

Array = np.ndarray
RECOVERY_STEPS = 400


@dataclass(frozen=True)
class TransformerConfiguration:
    """One converted transformer and a display name.

    ``forward_path`` is ``float`` (ordinary predict), ``int8_dequant`` (float
    mats rebuilt from codes), or ``int8_scaled`` (scaled integer path). Scaled
    rows carry an ``int8`` network; ``params`` still holds the float shapes used
    for FLOP and parameter counts.
    """

    name: str
    params: TransformerParameters
    forward_path: str = "float"
    int8: TransformerInt8 | None = None


def prune_ffn(params: TransformerParameters, fraction: float) -> TransformerParameters:
    """Shrink every dense FFN hidden width. Attention width is unchanged."""
    converted = params
    for index in range(len(params.blocks)):
        converted = prune_ffn_block(converted, index, fraction)
    return converted


def prune_ffn_block(
    params: TransformerParameters, block_index: int, fraction: float
) -> TransformerParameters:
    """Shrink the dense FFN of one block. The other blocks stay as they were."""
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"fraction must lie in [0, 1), got {fraction}")
    if block_index < 0 or block_index >= len(params.blocks):
        raise ValueError(f"block index {block_index} is outside 0..{len(params.blocks) - 1}")
    blocks = []
    for index, block in enumerate(params.blocks):
        if index != block_index:
            blocks.append(_copy_block(block))
            continue
        if len(block.ffn.weights) != 2:
            raise ValueError("prune_ffn expects dense two-map FFNs")
        w_ff1, w_ff2 = block.ffn.weights
        b_ff1, b_ff2 = block.ffn.biases
        scores = np.linalg.norm(w_ff2, axis=0)
        keep = _units_to_keep(scores, fraction)
        blocks.append(
            BlockParameters(
                ln1_weight=np.array(block.ln1_weight, copy=True),
                ln1_bias=np.array(block.ln1_bias, copy=True),
                w_qkv=np.array(block.w_qkv, copy=True),
                b_qkv=np.array(block.b_qkv, copy=True),
                w_o=np.array(block.w_o, copy=True),
                b_o=np.array(block.b_o, copy=True),
                ln2_weight=np.array(block.ln2_weight, copy=True),
                ln2_bias=np.array(block.ln2_bias, copy=True),
                ffn=dense_ffn(
                    np.array(w_ff1[keep], copy=True),
                    np.array(b_ff1[keep], copy=True),
                    np.array(w_ff2[:, keep], copy=True),
                    np.array(b_ff2, copy=True),
                ),
            )
        )
    return _replace_blocks(params, tuple(blocks))


def low_rank_ffn(params: TransformerParameters, fraction: float) -> TransformerParameters:
    """Replace each dense FFN with explicit thin SVD factors.

    Rank is ``max(1, floor(fraction * min(out, in)))``. GELU stays only after
    the expand pair. FLOPs count the thin matmuls that actually run.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must lie in (0, 1], got {fraction}")
    blocks = []
    for block in params.blocks:
        if len(block.ffn.weights) != 2:
            raise ValueError("low_rank_ffn expects dense two-map FFNs")
        factored = factor_ffn(block.ffn, fraction)
        assert_no_gelu_between_paired_factors(factored)
        blocks.append(
            BlockParameters(
                ln1_weight=np.array(block.ln1_weight, copy=True),
                ln1_bias=np.array(block.ln1_bias, copy=True),
                w_qkv=np.array(block.w_qkv, copy=True),
                b_qkv=np.array(block.b_qkv, copy=True),
                w_o=np.array(block.w_o, copy=True),
                b_o=np.array(block.b_o, copy=True),
                ln2_weight=np.array(block.ln2_weight, copy=True),
                ln2_bias=np.array(block.ln2_bias, copy=True),
                ffn=factored,
            )
        )
    return _replace_blocks(params, tuple(blocks))


def prune_heads_and_ffn(
    params: TransformerParameters, n_drop: int, fraction: float
) -> TransformerParameters:
    """Drop heads, then shrink FFN width. Both scores come from ``params`` maps.

    Head prune copies the FFN unchanged, so the later FFN scores are the
    baseline scores. The two conversions touch different tensors.
    """
    return prune_ffn(prune_heads(params, n_drop), fraction)


def prune_heads(params: TransformerParameters, n_drop: int) -> TransformerParameters:
    """Drop the lowest-scoring attention heads in every block.

    Score is the L2 norm of that head's columns in ``W_o``. Residual width
    and ``d_head`` stay 64 and 16. At least one head remains.
    """
    converted = params
    for index, block in enumerate(params.blocks):
        if block_n_heads(block) != N_HEADS:
            raise ValueError("prune_heads expects the baseline 4-head blocks")
        converted = prune_heads_block(converted, index, n_drop)
    return converted


def prune_heads_block(
    params: TransformerParameters, block_index: int, n_drop: int
) -> TransformerParameters:
    """Drop the lowest-scoring heads in one block. The other blocks stay as they were."""
    if n_drop < 1:
        raise ValueError(f"n_drop must be at least 1, got {n_drop}")
    if block_index < 0 or block_index >= len(params.blocks):
        raise ValueError(f"block index {block_index} is outside 0..{len(params.blocks) - 1}")
    blocks = []
    for index, block in enumerate(params.blocks):
        if index != block_index:
            blocks.append(_copy_block(block))
            continue
        n_heads = block_n_heads(block)
        if n_heads != N_HEADS:
            raise ValueError("prune_heads expects the baseline 4-head blocks")
        keep_count = n_heads - n_drop
        if keep_count < 1:
            raise ValueError(f"cannot drop {n_drop} heads from {n_heads}")
        scores = np.array(
            [
                np.linalg.norm(block.w_o[:, head * D_HEAD : (head + 1) * D_HEAD])
                for head in range(n_heads)
            ]
        )
        order = np.argsort(scores)
        dropped = set(order[:n_drop].tolist())
        keep = [head for head in range(n_heads) if head not in dropped]
        q_rows, k_rows, v_rows = [], [], []
        o_cols = []
        width = n_heads * D_HEAD
        for head in keep:
            sl = slice(head * D_HEAD, (head + 1) * D_HEAD)
            q_rows.append(block.w_qkv[sl])
            k_rows.append(block.w_qkv[width + sl.start : width + sl.stop])
            v_rows.append(block.w_qkv[2 * width + sl.start : 2 * width + sl.stop])
            o_cols.append(block.w_o[:, sl])
        q_bias = np.concatenate(
            [block.b_qkv[head * D_HEAD : (head + 1) * D_HEAD] for head in keep]
        )
        k_bias = np.concatenate(
            [block.b_qkv[width + head * D_HEAD : width + (head + 1) * D_HEAD] for head in keep]
        )
        v_bias = np.concatenate(
            [
                block.b_qkv[2 * width + head * D_HEAD : 2 * width + (head + 1) * D_HEAD]
                for head in keep
            ]
        )
        blocks.append(
            BlockParameters(
                ln1_weight=np.array(block.ln1_weight, copy=True),
                ln1_bias=np.array(block.ln1_bias, copy=True),
                w_qkv=np.concatenate(q_rows + k_rows + v_rows, axis=0),
                b_qkv=np.concatenate([q_bias, k_bias, v_bias], axis=0),
                w_o=np.concatenate(o_cols, axis=1),
                b_o=np.array(block.b_o, copy=True),
                ln2_weight=np.array(block.ln2_weight, copy=True),
                ln2_bias=np.array(block.ln2_bias, copy=True),
                ffn=_copy_ffn(block.ffn),
            )
        )
    return _replace_blocks(params, tuple(blocks))


def int8_dequant(params: TransformerParameters) -> TransformerParameters:
    """Quantize every 2-D weight and store the dequantized float reconstruction."""
    arrays = parameter_list(params)
    for index, array in enumerate(arrays):
        if array.ndim != 2:
            continue
        codes, scale = quantize_matrix(array)
        arrays[index] = codes.astype(np.float64) * scale[:, None]
    return parameters_from_list(arrays)


def recover(
    params: TransformerParameters,
    train_images: Array,
    train_labels: Array,
    steps: int = RECOVERY_STEPS,
    learning_rate: float = 1e-3,
    batch_size: int = 128,
    seed: int = 0,
) -> TransformerParameters:
    """Short Adam fine-tune. The input params are not modified."""
    arrays = parameter_list(params)
    optimizer = ListAdam(learning_rate=learning_rate)
    rng = np.random.default_rng(seed)
    n = train_images.shape[0]
    order = rng.permutation(n)
    cursor = 0
    for _step in range(steps):
        if cursor + batch_size > n:
            order = rng.permutation(n)
            cursor = 0
        batch_idx = order[cursor : cursor + batch_size]
        cursor += batch_size
        current = parameters_from_list(arrays)
        cache = forward(train_images[batch_idx], current)
        grads = backward(cache, current, train_labels[batch_idx])
        arrays = optimizer.step(arrays, grads)
    return parameters_from_list(arrays)


def build_configurations(
    baseline: TransformerParameters,
    train_images: Array,
    train_labels: Array,
    recovery_steps: int = RECOVERY_STEPS,
) -> list[TransformerConfiguration]:
    """Fixed transformer grid: explicit FFN factors plus scaled INT8 rows."""
    configs = [TransformerConfiguration("baseline", baseline)]
    configs.append(
        TransformerConfiguration(
            "int8 dequant",
            int8_dequant(baseline),
            forward_path="int8_dequant",
        )
    )
    baseline_int8 = quantize_transformer(baseline)
    configs.append(
        TransformerConfiguration(
            "int8 scaled",
            dequantize_transformer(baseline_int8),
            forward_path="int8_scaled",
            int8=baseline_int8,
        )
    )

    pruned: dict[float, TransformerParameters] = {}
    recovered: dict[float, TransformerParameters] = {}
    for fraction in (0.1, 0.2, 0.3):
        converted = prune_ffn(baseline, fraction)
        pruned[fraction] = converted
        recovered_net = recover(converted, train_images, train_labels, steps=recovery_steps)
        recovered[fraction] = recovered_net
        configs.append(TransformerConfiguration(f"ffn prune {fraction:.0%}", converted))
        configs.append(
            TransformerConfiguration(f"ffn prune {fraction:.0%} + recover", recovered_net)
        )

    for fraction in (0.5, 0.25):
        converted = low_rank_ffn(baseline, fraction)
        configs.append(
            TransformerConfiguration(f"ffn low-rank {fraction:g}", converted)
        )
        configs.append(
            TransformerConfiguration(
                f"ffn low-rank {fraction:g} + recover",
                recover(converted, train_images, train_labels, steps=recovery_steps),
            )
        )

    combined = low_rank_ffn(pruned[0.2], 0.5)
    configs.append(TransformerConfiguration("ffn prune 20% + low-rank 0.5", combined))
    recovered_combined = recover(combined, train_images, train_labels, steps=recovery_steps)
    configs.append(
        TransformerConfiguration("ffn prune 20% + low-rank 0.5 + recover", recovered_combined)
    )
    recovered_prune20 = recovered[0.2]
    configs.append(
        TransformerConfiguration(
            "int8 of ffn prune 20% + recover",
            int8_dequant(recovered_prune20),
            forward_path="int8_dequant",
        )
    )
    prune20_int8 = quantize_transformer(recovered_prune20)
    configs.append(
        TransformerConfiguration(
            "int8 scaled of ffn prune 20% + recover",
            dequantize_transformer(prune20_int8),
            forward_path="int8_scaled",
            int8=prune20_int8,
        )
    )
    for n_drop in (1, 2):
        converted = prune_heads(baseline, n_drop)
        configs.append(TransformerConfiguration(f"head prune {n_drop}", converted))
        configs.append(
            TransformerConfiguration(
                f"head prune {n_drop} + recover",
                recover(converted, train_images, train_labels, steps=recovery_steps),
            )
        )
    for n_drop in (1, 2):
        converted = prune_heads_and_ffn(baseline, n_drop, 0.3)
        configs.append(
            TransformerConfiguration(f"head prune {n_drop} + ffn prune 30%", converted)
        )
        configs.append(
            TransformerConfiguration(
                f"head prune {n_drop} + ffn prune 30% + recover",
                recover(converted, train_images, train_labels, steps=recovery_steps),
            )
        )
    return configs


def _units_to_keep(scores: Array, fraction: float) -> Array:
    width = scores.shape[0]
    remove = min(width - 1, int(np.floor(fraction * width)))
    if remove <= 0:
        return np.arange(width)
    order = np.argsort(scores)
    dropped = set(order[:remove].tolist())
    return np.asarray([index for index in range(width) if index not in dropped], dtype=np.int64)


def _copy_ffn(ffn: FFNParameters) -> FFNParameters:
    return FFNParameters(
        weights=tuple(np.array(weight, copy=True) for weight in ffn.weights),
        biases=tuple(np.array(bias, copy=True) for bias in ffn.biases),
        activations=ffn.activations,
    )


def _copy_block(block: BlockParameters) -> BlockParameters:
    return BlockParameters(
        ln1_weight=np.array(block.ln1_weight, copy=True),
        ln1_bias=np.array(block.ln1_bias, copy=True),
        w_qkv=np.array(block.w_qkv, copy=True),
        b_qkv=np.array(block.b_qkv, copy=True),
        w_o=np.array(block.w_o, copy=True),
        b_o=np.array(block.b_o, copy=True),
        ln2_weight=np.array(block.ln2_weight, copy=True),
        ln2_bias=np.array(block.ln2_bias, copy=True),
        ffn=_copy_ffn(block.ffn),
    )


def _replace_blocks(
    params: TransformerParameters, blocks: tuple[BlockParameters, ...]
) -> TransformerParameters:
    return TransformerParameters(
        patch_w=np.array(params.patch_w, copy=True),
        patch_b=np.array(params.patch_b, copy=True),
        class_token=np.array(params.class_token, copy=True),
        positions=np.array(params.positions, copy=True),
        blocks=blocks,
        final_ln_weight=np.array(params.final_ln_weight, copy=True),
        final_ln_bias=np.array(params.final_ln_bias, copy=True),
        classifier_w=np.array(params.classifier_w, copy=True),
        classifier_b=np.array(params.classifier_b, copy=True),
    )
