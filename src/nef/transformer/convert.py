"""FFN prune, FFN low-rank, INT8 dequant/scaled, and short recovery for the transformer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nef.convert.int8 import quantize_matrix
from nef.transformer.int8 import TransformerInt8, dequantize_transformer, quantize_transformer
from nef.transformer.model import (
    BlockParameters,
    TransformerParameters,
    backward,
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
    """Shrink every FFN hidden width. Attention width is unchanged."""
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"fraction must lie in [0, 1), got {fraction}")
    blocks = []
    for block in params.blocks:
        scores = np.linalg.norm(block.w_ff2, axis=0)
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
                w_ff1=np.array(block.w_ff1[keep], copy=True),
                b_ff1=np.array(block.b_ff1[keep], copy=True),
                w_ff2=np.array(block.w_ff2[:, keep], copy=True),
                b_ff2=np.array(block.b_ff2, copy=True),
            )
        )
    return _replace_blocks(params, tuple(blocks))


def low_rank_ffn(params: TransformerParameters, fraction: float) -> TransformerParameters:
    """Replace each FFN matrix by its truncated-SVD reconstruction.

    Rank is ``max(1, floor(fraction * min(out, in)))``. The forward graph
    stays two FFN matmuls with GELU between them; the stored matrices are the
    reconstructed dense maps at that numerical rank. Explicit thin factors
    (and FLOP counts that use ``2*r*(in+out)``) are a follow-on.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must lie in (0, 1], got {fraction}")
    blocks = []
    for block in params.blocks:
        w1 = _truncate(block.w_ff1, fraction)
        w2 = _truncate(block.w_ff2, fraction)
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
                w_ff1=w1,
                b_ff1=np.array(block.b_ff1, copy=True),
                w_ff2=w2,
                b_ff2=np.array(block.b_ff2, copy=True),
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
    """Fixed transformer grid from the specification (plus scaled INT8 rows)."""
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
    return configs


def _units_to_keep(scores: Array, fraction: float) -> Array:
    width = scores.shape[0]
    remove = min(width - 1, int(np.floor(fraction * width)))
    if remove <= 0:
        return np.arange(width)
    order = np.argsort(scores)
    dropped = set(order[:remove].tolist())
    return np.asarray([index for index in range(width) if index not in dropped], dtype=np.int64)


def _truncate(weight: Array, fraction: float) -> Array:
    out_features, in_features = weight.shape
    full_rank = min(out_features, in_features)
    rank = max(1, int(np.floor(fraction * full_rank)))
    if rank >= full_rank:
        return np.array(weight, copy=True)
    left, singular, right = np.linalg.svd(weight, full_matrices=False)
    return (left[:, :rank] * singular[:rank]) @ right[:rank, :]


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
