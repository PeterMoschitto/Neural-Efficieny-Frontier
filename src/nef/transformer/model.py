"""Tiny Fashion-MNIST patch transformer: parameters, forward, shapes, FLOPs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nef.nn.activations import softmax
from nef.nn.linear import linear, linear_backward
from nef.nn.loss import mean_cross_entropy
from nef.transformer.attention import attention_backward, attention_forward
from nef.transformer.ops import gelu, gelu_backward, layer_norm, layer_norm_backward
from nef.transformer.patches import (
    N_PATCHES,
    PATCH_DIM,
    extract_patches,
)

Array = np.ndarray

D_MODEL = 64
N_HEADS = 4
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
    w_ff1: Array
    b_ff1: Array
    w_ff2: Array
    b_ff2: Array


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
                w_ff1=xavier(D_FF, D_MODEL),
                b_ff1=zeros(D_FF),
                w_ff2=xavier(D_MODEL, D_FF),
                b_ff2=zeros(D_MODEL),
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


def parameter_list(params: TransformerParameters) -> list[Array]:
    """Ordered mutable copies used by the optimizer."""
    arrays: list[Array] = [
        params.patch_w.copy(),
        params.patch_b.copy(),
        params.class_token.copy(),
        params.positions.copy(),
    ]
    for block in params.blocks:
        arrays.extend(
            [
                block.ln1_weight.copy(),
                block.ln1_bias.copy(),
                block.w_qkv.copy(),
                block.b_qkv.copy(),
                block.w_o.copy(),
                block.b_o.copy(),
                block.ln2_weight.copy(),
                block.ln2_bias.copy(),
                block.w_ff1.copy(),
                block.b_ff1.copy(),
                block.w_ff2.copy(),
                block.b_ff2.copy(),
            ]
        )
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
    """Rebuild a frozen parameter object from :func:`parameter_list` order."""
    expected = 4 + N_LAYERS * 12 + 4
    if len(arrays) != expected:
        raise ValueError(f"expected {expected} arrays, got {len(arrays)}")
    index = 0

    def take() -> Array:
        nonlocal index
        value = np.array(arrays[index], dtype=np.float64, copy=True)
        index += 1
        return value

    patch_w, patch_b = take(), take()
    class_token, positions = take(), take()
    blocks = []
    for _ in range(N_LAYERS):
        blocks.append(
            BlockParameters(
                ln1_weight=take(),
                ln1_bias=take(),
                w_qkv=take(),
                b_qkv=take(),
                w_o=take(),
                b_o=take(),
                ln2_weight=take(),
                ln2_bias=take(),
                w_ff1=take(),
                b_ff1=take(),
                w_ff2=take(),
                b_ff2=take(),
            )
        )
    return TransformerParameters(
        patch_w=patch_w,
        patch_b=patch_b,
        class_token=class_token,
        positions=positions,
        blocks=tuple(blocks),
        final_ln_weight=take(),
        final_ln_bias=take(),
        classifier_w=take(),
        classifier_b=take(),
    )


def count_parameters(params: TransformerParameters) -> int:
    return int(sum(array.size for array in parameter_list(params)))


def parameter_bytes(params: TransformerParameters) -> int:
    return count_parameters(params) * 8


def dominant_flops(params: TransformerParameters, batch_size: int = 1) -> int:
    """Matmul FLOPs for one example (batch_size scales linearly).

    Counts ``2 * out * in`` per linear map, times sequence length where the
    map runs per token. Attention score and value products are included.
    FFN widths come from the stored matrices so pruned nets count less.
    """
    seq = SEQ_LEN
    # patch embed: 16 tokens
    flops = N_PATCHES * 2 * params.patch_w.shape[0] * params.patch_w.shape[1]
    for block in params.blocks:
        d_model = block.w_o.shape[0]
        # QKV and output projections
        flops += seq * 2 * block.w_qkv.shape[0] * block.w_qkv.shape[1]
        flops += seq * 2 * block.w_o.shape[0] * block.w_o.shape[1]
        # attention: scores QK^T and weights @ V, per head
        d_head = d_model // N_HEADS
        flops += N_HEADS * 2 * seq * seq * d_head
        flops += N_HEADS * 2 * seq * seq * d_head
        # FFN
        flops += seq * 2 * block.w_ff1.shape[0] * block.w_ff1.shape[1]
        flops += seq * 2 * block.w_ff2.shape[0] * block.w_ff2.shape[1]
    # classifier on one token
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
    ffn_hidden: list[Array]
    ffn_activated: list[Array]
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
    ffn_hidden: list[Array] = []
    ffn_activated: list[Array] = []
    ffn_out: list[Array] = []

    current = tokens
    for block in params.blocks:
        block_inputs.append(current)
        normed, mean1, inv1 = layer_norm(current, block.ln1_weight, block.ln1_bias)
        attn_ln.append((normed, mean1, inv1, current))
        attended, cache = attention_forward(
            normed, block.w_qkv, block.b_qkv, block.w_o, block.b_o, N_HEADS
        )
        attn_caches.append(cache)
        attn_out.append(attended)
        current = current + attended
        normed2, mean2, inv2 = layer_norm(current, block.ln2_weight, block.ln2_bias)
        ffn_ln.append((normed2, mean2, inv2, current))
        flat = normed2.reshape(batch * SEQ_LEN, D_MODEL)
        hidden = linear(flat, block.w_ff1, block.b_ff1)
        activated = gelu(hidden)
        projected = linear(activated, block.w_ff2, block.b_ff2).reshape(batch, SEQ_LEN, D_MODEL)
        ffn_width = block.w_ff1.shape[0]
        ffn_hidden.append(hidden.reshape(batch, SEQ_LEN, ffn_width))
        ffn_activated.append(activated.reshape(batch, SEQ_LEN, ffn_width))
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
        ffn_hidden=ffn_hidden,
        ffn_activated=ffn_activated,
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


def loss_and_accuracy(images: Array, labels: Array, params: TransformerParameters) -> tuple[float, float]:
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
    # Softmax + CE: (p - one_hot) / batch
    grad_logits = cache.probabilities.copy()
    grad_logits[np.arange(batch), labels] -= 1.0
    grad_logits /= batch

    grad_w_cls, grad_b_cls, grad_class = linear_backward(
        cache.class_state, params.classifier_w, grad_logits
    )
    grad_normalized = np.zeros_like(cache.final_tokens)
    # final LN was applied to final_tokens; class_state is normalized[:,0]
    # Rebuild normalized from forward: we need grad w.r.t. full normalized sequence.
    # Only token 0 received gradient from the classifier.
    # Recompute normalized for backward through final LN.
    normalized = (cache.final_ln_x - cache.final_mean) * cache.final_inv_std
    grad_normalized[:, 0, :] = grad_class
    grad_final_ln_w, grad_final_ln_b, grad_tokens = layer_norm_backward(
        cache.final_ln_x,
        params.final_ln_weight,
        grad_normalized,
        cache.final_mean,
        cache.final_inv_std,
    )
    _ = normalized

    grads_blocks: list[list[Array]] = []
    for layer in reversed(range(N_LAYERS)):
        block = params.blocks[layer]
        # current = residual_ffn_input + ffn_out; residual_ffn_input is after attention residual
        grad_ffn_out = grad_tokens
        grad_residual_ffn = grad_tokens
        normed2, mean2, inv2, ffn_residual_in = cache.ffn_ln[layer]
        ffn_width = cache.ffn_activated[layer].shape[-1]
        flat_act = cache.ffn_activated[layer].reshape(batch * SEQ_LEN, ffn_width)
        grad_w_ff2, grad_b_ff2, grad_act_flat = linear_backward(
            flat_act, block.w_ff2, grad_ffn_out.reshape(batch * SEQ_LEN, D_MODEL)
        )
        grad_act = grad_act_flat.reshape(batch, SEQ_LEN, ffn_width)
        hidden = cache.ffn_hidden[layer]
        grad_hidden = gelu_backward(hidden, grad_act)
        flat_norm = normed2.reshape(batch * SEQ_LEN, D_MODEL)
        grad_w_ff1, grad_b_ff1, grad_norm2_flat = linear_backward(
            flat_norm, block.w_ff1, grad_hidden.reshape(batch * SEQ_LEN, ffn_width)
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
            grad_attn_out, cache.attn_caches[layer], block.w_qkv, block.w_o, N_HEADS
        )
        grad_ln1_w, grad_ln1_b, grad_block_from_attn = layer_norm_backward(
            block_in, block.ln1_weight, grad_norm1, mean1, inv1
        )
        grad_tokens = grad_attn_residual + grad_block_from_attn
        grads_blocks.append(
            [
                grad_ln1_w,
                grad_ln1_b,
                grad_w_qkv,
                grad_b_qkv,
                grad_w_o,
                grad_b_o,
                grad_ln2_w,
                grad_ln2_b,
                grad_w_ff1,
                grad_b_ff1,
                grad_w_ff2,
                grad_b_ff2,
            ]
        )

    grads_blocks.reverse()
    # tokens = concat(class, embedded) + positions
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
