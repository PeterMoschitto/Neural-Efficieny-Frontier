"""Tiny Fashion-MNIST patch transformer: parameters, forward, shapes, FLOPs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nef.nn.activations import softmax
from nef.nn.linear import linear, linear_backward
from nef.nn.loss import mean_cross_entropy
from nef.transformer.attention import attention_backward, attention_forward
from nef.transformer.ffn import (
    FFNParameters,
    dense_ffn,
    ffn_backward,
    ffn_flops,
    ffn_forward,
    ffn_from_arrays,
    ffn_parameter_arrays,
)
from nef.transformer.ops import layer_norm, layer_norm_backward
from nef.transformer.patches import (
    N_PATCHES,
    PATCH_DIM,
    extract_patches,
)

Array = np.ndarray

D_MODEL = 64
N_HEADS = 4
D_HEAD = D_MODEL // N_HEADS
N_LAYERS = 2
D_FF = 128
N_CLASSES = 10
SEQ_LEN = N_PATCHES + 1  # class token + patches


@dataclass(frozen=True)
class BlockParameters:
    """One pre-norm encoder block."""

    ln1_weight: Array
    ln1_bias: Array
    w_qkv: Array
    b_qkv: Array
    w_o: Array
    b_o: Array
    ln2_weight: Array
    ln2_bias: Array
    ffn: FFNParameters

    @property
    def w_ff1(self) -> Array:
        """Expand weight for dense FFNs, or the reconstructed expand for tools."""
        if len(self.ffn.weights) == 2:
            return self.ffn.weights[0]
        if self.ffn.activations[0] == "gelu":
            return self.ffn.weights[0]
        return self.ffn.weights[1] @ self.ffn.weights[0]

    @property
    def b_ff1(self) -> Array:
        if len(self.ffn.weights) == 2:
            return self.ffn.biases[0]
        if self.ffn.activations[0] == "gelu":
            return self.ffn.biases[0]
        return self.ffn.biases[1]

    @property
    def w_ff2(self) -> Array:
        if len(self.ffn.weights) == 2:
            return self.ffn.weights[1]
        if len(self.ffn.weights) == 4:
            return self.ffn.weights[3] @ self.ffn.weights[2]
        # three-map forms: last two or last one
        if self.ffn.activations[0] == "gelu":
            return self.ffn.weights[2] @ self.ffn.weights[1]
        return self.ffn.weights[-1]

    @property
    def b_ff2(self) -> Array:
        return self.ffn.biases[-1]


@dataclass(frozen=True)
class TransformerParameters:
    """All float64 arrays of the patch transformer."""

    patch_w: Array
    patch_b: Array
    class_token: Array
    positions: Array
    blocks: tuple[BlockParameters, ...]
    final_ln_weight: Array
    final_ln_bias: Array
    classifier_w: Array
    classifier_b: Array


def initialize_transformer(seed: int = 0) -> TransformerParameters:
    """Xavier linears, unit LayerNorm scales, small token/position noise."""
    rng = np.random.default_rng(seed)

    def xavier(out_features: int, in_features: int) -> Array:
        limit = np.sqrt(6.0 / (in_features + out_features))
        return rng.uniform(-limit, limit, size=(out_features, in_features))

    def zeros(size: int) -> Array:
        return np.zeros(size, dtype=np.float64)

    blocks = []
    for _ in range(N_LAYERS):
        blocks.append(
            BlockParameters(
                ln1_weight=np.ones(D_MODEL),
                ln1_bias=zeros(D_MODEL),
                w_qkv=xavier(3 * D_MODEL, D_MODEL),
                b_qkv=zeros(3 * D_MODEL),
                w_o=xavier(D_MODEL, D_MODEL),
                b_o=zeros(D_MODEL),
                ln2_weight=np.ones(D_MODEL),
                ln2_bias=zeros(D_MODEL),
                ffn=dense_ffn(
                    xavier(D_FF, D_MODEL),
                    zeros(D_FF),
                    xavier(D_MODEL, D_FF),
                    zeros(D_MODEL),
                ),
            )
        )
    return TransformerParameters(
        patch_w=xavier(D_MODEL, PATCH_DIM),
        patch_b=zeros(D_MODEL),
        class_token=rng.normal(0.0, 0.02, size=(1, 1, D_MODEL)),
        positions=rng.normal(0.0, 0.02, size=(1, SEQ_LEN, D_MODEL)),
        blocks=tuple(blocks),
        final_ln_weight=np.ones(D_MODEL),
        final_ln_bias=zeros(D_MODEL),
        classifier_w=xavier(N_CLASSES, D_MODEL),
        classifier_b=zeros(N_CLASSES),
    )


def _block_prefix_arrays(block: BlockParameters) -> list[Array]:
    return [
        block.ln1_weight.copy(),
        block.ln1_bias.copy(),
        block.w_qkv.copy(),
        block.b_qkv.copy(),
        block.w_o.copy(),
        block.b_o.copy(),
        block.ln2_weight.copy(),
        block.ln2_bias.copy(),
    ]


def parameter_list(params: TransformerParameters) -> list[Array]:
    """Ordered mutable copies used by the optimizer."""
    arrays: list[Array] = [
        params.patch_w.copy(),
        params.patch_b.copy(),
        params.class_token.copy(),
        params.positions.copy(),
    ]
    for block in params.blocks:
        arrays.extend(_block_prefix_arrays(block))
        arrays.extend(ffn_parameter_arrays(block.ffn))
    arrays.extend(
        [
            params.final_ln_weight.copy(),
            params.final_ln_bias.copy(),
            params.classifier_w.copy(),
            params.classifier_b.copy(),
        ]
    )
    return arrays


def parameters_from_list(arrays: list[Array]) -> TransformerParameters:
    """Rebuild a frozen parameter object from :func:`parameter_list` order.

    All blocks in one list share the same FFN map count. Dense uses 2 maps
    per block (32 arrays total). Fully factored uses 4 maps (40 arrays).
    """
    if len(arrays) < 8:
        raise ValueError(f"not enough parameter arrays, got {len(arrays)}")
    body_len = len(arrays) - 8
    if body_len % N_LAYERS != 0:
        raise ValueError(
            f"block arrays length {body_len} is not divisible by {N_LAYERS}"
        )
    per_block = body_len // N_LAYERS
    if per_block < 12 or (per_block - 8) % 2 != 0:
        raise ValueError(f"invalid per-block array count {per_block}")
    n_maps = (per_block - 8) // 2
    activations = _activations_for_maps(n_maps)

    remaining = [np.array(array, dtype=np.float64, copy=True) for array in arrays]
    patch_w = remaining.pop(0)
    patch_b = remaining.pop(0)
    class_token = remaining.pop(0)
    positions = remaining.pop(0)
    tail = remaining[-4:]
    body = remaining[:-4]

    blocks = []
    cursor = 0
    for _layer in range(N_LAYERS):
        prefix = body[cursor : cursor + 8]
        cursor += 8
        ffn_arrays = body[cursor : cursor + 2 * n_maps]
        cursor += 2 * n_maps
        ffn, _rest = ffn_from_arrays(ffn_arrays, activations)
        blocks.append(
            BlockParameters(
                ln1_weight=prefix[0],
                ln1_bias=prefix[1],
                w_qkv=prefix[2],
                b_qkv=prefix[3],
                w_o=prefix[4],
                b_o=prefix[5],
                ln2_weight=prefix[6],
                ln2_bias=prefix[7],
                ffn=ffn,
            )
        )
    return TransformerParameters(
        patch_w=patch_w,
        patch_b=patch_b,
        class_token=class_token,
        positions=positions,
        blocks=tuple(blocks),
        final_ln_weight=tail[0],
        final_ln_bias=tail[1],
        classifier_w=tail[2],
        classifier_b=tail[3],
    )


def _activations_for_maps(n_maps: int) -> tuple[str, ...]:
    if n_maps == 2:
        return ("gelu", "identity")
    if n_maps == 4:
        return ("identity", "gelu", "identity", "identity")
    if n_maps == 3:
        return ("identity", "gelu", "identity")
    raise ValueError(f"unsupported FFN map count {n_maps}")


def count_parameters(params: TransformerParameters) -> int:
    return int(sum(array.size for array in parameter_list(params)))


def parameter_bytes(params: TransformerParameters) -> int:
    return count_parameters(params) * 8


def block_n_heads(block: BlockParameters) -> int:
    """Head count inferred from the concatenated attention width."""
    width = int(block.w_o.shape[1])
    if width % D_HEAD != 0:
        raise ValueError(f"attention width {width} is not divisible by d_head {D_HEAD}")
    n_heads = width // D_HEAD
    if n_heads < 1:
        raise ValueError("a block needs at least one attention head")
    return n_heads


def dominant_flops(params: TransformerParameters, batch_size: int = 1) -> int:
    """Matmul FLOPs for one example (batch_size scales linearly)."""
    seq = SEQ_LEN
    flops = N_PATCHES * 2 * params.patch_w.shape[0] * params.patch_w.shape[1]
    for block in params.blocks:
        n_heads = block_n_heads(block)
        flops += seq * 2 * block.w_qkv.shape[0] * block.w_qkv.shape[1]
        flops += seq * 2 * block.w_o.shape[0] * block.w_o.shape[1]
        flops += n_heads * 2 * seq * seq * D_HEAD
        flops += n_heads * 2 * seq * seq * D_HEAD
        flops += ffn_flops(block.ffn, seq)
    flops += 2 * params.classifier_w.shape[0] * params.classifier_w.shape[1]
    return int(flops * batch_size)


@dataclass
class ForwardCache:
    """Activations retained for backward."""

    images: Array
    patches: Array
    embedded: Array
    tokens: Array
    block_inputs: list[Array]
    attn_ln: list[tuple[Array, Array, Array, Array]]
    attn_out: list[Array]
    attn_caches: list
    ffn_ln: list[tuple[Array, Array, Array, Array]]
    ffn_posts: list[list[Array]]
    ffn_out: list[Array]
    final_tokens: Array
    final_ln_x: Array
    final_mean: Array
    final_inv_std: Array
    class_state: Array
    logits: Array
    probabilities: Array


def forward(images: Array, params: TransformerParameters) -> ForwardCache:
    """Run the full network. ``images`` is ``(batch, 784)`` or ``(batch, 28, 28)``."""
    patches = extract_patches(images)
    batch = patches.shape[0]
    flat_patches = patches.reshape(batch * N_PATCHES, PATCH_DIM)
    embedded = linear(flat_patches, params.patch_w, params.patch_b).reshape(
        batch, N_PATCHES, D_MODEL
    )
    class_tokens = np.repeat(params.class_token, batch, axis=0)
    tokens = np.concatenate([class_tokens, embedded], axis=1) + params.positions

    block_inputs: list[Array] = []
    attn_ln: list[tuple[Array, Array, Array, Array]] = []
    attn_out: list[Array] = []
    attn_caches: list = []
    ffn_ln: list[tuple[Array, Array, Array, Array]] = []
    ffn_posts: list[list[Array]] = []
    ffn_out: list[Array] = []

    current = tokens
    for block in params.blocks:
        block_inputs.append(current)
        normed, mean1, inv1 = layer_norm(current, block.ln1_weight, block.ln1_bias)
        attn_ln.append((normed, mean1, inv1, current))
        attended, cache = attention_forward(
            normed, block.w_qkv, block.b_qkv, block.w_o, block.b_o, block_n_heads(block)
        )
        attn_caches.append(cache)
        attn_out.append(attended)
        current = current + attended
        normed2, mean2, inv2 = layer_norm(current, block.ln2_weight, block.ln2_bias)
        ffn_ln.append((normed2, mean2, inv2, current))
        flat = normed2.reshape(batch * SEQ_LEN, D_MODEL)
        projected_flat, _pres, posts = ffn_forward(flat, block.ffn)
        projected = projected_flat.reshape(batch, SEQ_LEN, D_MODEL)
        ffn_posts.append([post.reshape(batch, SEQ_LEN, post.shape[-1]) for post in posts])
        ffn_out.append(projected)
        current = current + projected

    final_ln_x = current
    normalized, final_mean, final_inv = layer_norm(
        current, params.final_ln_weight, params.final_ln_bias
    )
    class_state = normalized[:, 0, :]
    logits = linear(class_state, params.classifier_w, params.classifier_b)
    probabilities = softmax(logits)
    return ForwardCache(
        images=np.asarray(images, dtype=np.float64),
        patches=patches,
        embedded=embedded,
        tokens=tokens,
        block_inputs=block_inputs,
        attn_ln=attn_ln,
        attn_out=attn_out,
        attn_caches=attn_caches,
        ffn_ln=ffn_ln,
        ffn_posts=ffn_posts,
        ffn_out=ffn_out,
        final_tokens=current,
        final_ln_x=final_ln_x,
        final_mean=final_mean,
        final_inv_std=final_inv,
        class_state=class_state,
        logits=logits,
        probabilities=probabilities,
    )


def predict(images: Array, params: TransformerParameters) -> Array:
    return forward(images, params).probabilities


def loss_and_accuracy(
    images: Array, labels: Array, params: TransformerParameters
) -> tuple[float, float]:
    total_loss = 0.0
    correct = 0
    for start in range(0, images.shape[0], 256):
        stop = min(start + 256, images.shape[0])
        probabilities = predict(images[start:stop], params)
        batch_labels = labels[start:stop]
        total_loss += mean_cross_entropy(probabilities, batch_labels) * (stop - start)
        correct += int(np.sum(np.argmax(probabilities, axis=1) == batch_labels))
    count = images.shape[0]
    return total_loss / count, correct / count


def backward(cache: ForwardCache, params: TransformerParameters, labels: Array) -> list[Array]:
    """Return gradients in :func:`parameter_list` order. Loss is mean CE."""
    batch = cache.logits.shape[0]
    grad_logits = cache.probabilities.copy()
    grad_logits[np.arange(batch), labels] -= 1.0
    grad_logits /= batch

    grad_w_cls, grad_b_cls, grad_class = linear_backward(
        cache.class_state, params.classifier_w, grad_logits
    )
    grad_normalized = np.zeros_like(cache.final_tokens)
    grad_normalized[:, 0, :] = grad_class
    grad_final_ln_w, grad_final_ln_b, grad_tokens = layer_norm_backward(
        cache.final_ln_x,
        params.final_ln_weight,
        grad_normalized,
        cache.final_mean,
        cache.final_inv_std,
    )

    grads_blocks: list[list[Array]] = []
    for layer in reversed(range(N_LAYERS)):
        block = params.blocks[layer]
        grad_ffn_out = grad_tokens
        grad_residual_ffn = grad_tokens
        normed2, mean2, inv2, ffn_residual_in = cache.ffn_ln[layer]
        posts_flat = [
            post.reshape(batch * SEQ_LEN, post.shape[-1]) for post in cache.ffn_posts[layer]
        ]
        grad_ws, grad_bs, grad_norm2_flat = ffn_backward(
            grad_ffn_out.reshape(batch * SEQ_LEN, D_MODEL),
            block.ffn,
            normed2.reshape(batch * SEQ_LEN, D_MODEL),
            posts_flat,
        )
        grad_norm2 = grad_norm2_flat.reshape(batch, SEQ_LEN, D_MODEL)
        grad_ln2_w, grad_ln2_b, grad_ffn_in = layer_norm_backward(
            ffn_residual_in, block.ln2_weight, grad_norm2, mean2, inv2
        )
        grad_after_attn = grad_residual_ffn + grad_ffn_in

        grad_attn_out = grad_after_attn
        grad_attn_residual = grad_after_attn
        normed1, mean1, inv1, block_in = cache.attn_ln[layer]
        grad_w_qkv, grad_b_qkv, grad_w_o, grad_b_o, grad_norm1 = attention_backward(
            grad_attn_out,
            cache.attn_caches[layer],
            block.w_qkv,
            block.w_o,
            block_n_heads(block),
        )
        grad_ln1_w, grad_ln1_b, grad_block_from_attn = layer_norm_backward(
            block_in, block.ln1_weight, grad_norm1, mean1, inv1
        )
        grad_tokens = grad_attn_residual + grad_block_from_attn
        block_grads = [
            grad_ln1_w,
            grad_ln1_b,
            grad_w_qkv,
            grad_b_qkv,
            grad_w_o,
            grad_b_o,
            grad_ln2_w,
            grad_ln2_b,
        ]
        for grad_w, grad_b in zip(grad_ws, grad_bs):
            block_grads.append(grad_w)
            block_grads.append(grad_b)
        grads_blocks.append(block_grads)

    grads_blocks.reverse()
    grad_positions = np.sum(grad_tokens, axis=0, keepdims=True)
    grad_class_token = np.sum(grad_tokens[:, :1, :], axis=0, keepdims=True)
    grad_embedded = grad_tokens[:, 1:, :]
    flat_patches = cache.patches.reshape(batch * N_PATCHES, PATCH_DIM)
    grad_patch_w, grad_patch_b, _grad_patches = linear_backward(
        flat_patches, params.patch_w, grad_embedded.reshape(batch * N_PATCHES, D_MODEL)
    )

    result = [grad_patch_w, grad_patch_b, grad_class_token, grad_positions]
    for block_grads in grads_blocks:
        result.extend(block_grads)
    result.extend([grad_final_ln_w, grad_final_ln_b, grad_w_cls, grad_b_cls])
    return result
