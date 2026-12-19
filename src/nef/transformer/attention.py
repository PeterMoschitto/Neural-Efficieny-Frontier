"""Multi-head scaled dot-product attention."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nef.nn.activations import softmax
from nef.nn.linear import linear, linear_backward

Array = np.ndarray


@dataclass(frozen=True)
class AttentionCache:
    """Tensors needed to backpropagate through one attention block."""

    x: Array
    q: Array
    k: Array
    v: Array
    scores: Array
    weights: Array
    combined: Array


def split_heads(x: Array, n_heads: int) -> Array:
    """``(batch, seq, attn_width)`` → ``(batch, n_heads, seq, d_head)``."""
    batch, seq, attn_width = x.shape
    if attn_width % n_heads != 0:
        raise ValueError(f"attn_width {attn_width} is not divisible by n_heads {n_heads}")
    d_head = attn_width // n_heads
    return x.reshape(batch, seq, n_heads, d_head).transpose(0, 2, 1, 3)


def merge_heads(x: Array) -> Array:
    """``(batch, n_heads, seq, d_head)`` → ``(batch, seq, attn_width)``."""
    batch, n_heads, seq, d_head = x.shape
    return x.transpose(0, 2, 1, 3).reshape(batch, seq, n_heads * d_head)


def attention_width(w_qkv: Array, w_o: Array) -> int:
    """Concatenated head width after Q, K, or V. Residual width is ``w_o.shape[0]``."""
    if w_qkv.shape[0] % 3 != 0:
        raise ValueError(f"QKV output width {w_qkv.shape[0]} is not divisible by 3")
    width = int(w_qkv.shape[0] // 3)
    if w_o.shape[1] != width:
        raise ValueError(
            f"W_o input width {w_o.shape[1]} must equal attention width {width}"
        )
    return width


def attention_forward(
    x: Array,
    w_qkv: Array,
    b_qkv: Array,
    w_o: Array,
    b_o: Array,
    n_heads: int,
) -> tuple[Array, AttentionCache]:
    """Return attention output and the cache for backward.

    ``x`` is ``(batch, seq, d_model)``. After a head drop, Q/K/V together
    occupy ``3 * n_heads * d_head`` units, which may be smaller than
    ``3 * d_model``. ``W_o`` maps that narrower concatenated width back to
    ``d_model``.
    """
    batch, seq, d_model = x.shape
    width = attention_width(w_qkv, w_o)
    if width % n_heads != 0:
        raise ValueError(f"attention width {width} is not divisible by n_heads {n_heads}")
    if w_o.shape[0] != d_model:
        raise ValueError(f"W_o output width {w_o.shape[0]} must equal d_model {d_model}")
    flat = x.reshape(batch * seq, d_model)
    qkv = linear(flat, w_qkv, b_qkv).reshape(batch, seq, 3, width)
    q = split_heads(qkv[:, :, 0, :], n_heads)
    k = split_heads(qkv[:, :, 1, :], n_heads)
    v = split_heads(qkv[:, :, 2, :], n_heads)
    d_head = width // n_heads
    scores = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(d_head)
    # Softmax over the key axis.
    weights = softmax(scores.reshape(-1, seq)).reshape(batch, n_heads, seq, seq)
    combined = weights @ v
    merged = merge_heads(combined)
    out = linear(merged.reshape(batch * seq, width), w_o, b_o).reshape(batch, seq, d_model)
    cache = AttentionCache(x=x, q=q, k=k, v=v, scores=scores, weights=weights, combined=merged)
    return out, cache


def attention_backward(
    grad_out: Array,
    cache: AttentionCache,
    w_qkv: Array,
    w_o: Array,
    n_heads: int,
) -> tuple[Array, Array, Array, Array, Array]:
    """Return ``(grad_w_qkv, grad_b_qkv, grad_w_o, grad_b_o, grad_x)``."""
    batch, seq, d_model = cache.x.shape
    width = attention_width(w_qkv, w_o)
    flat_grad = grad_out.reshape(batch * seq, d_model)
    merged = cache.combined
    grad_w_o, grad_b_o, grad_merged_flat = linear_backward(
        merged.reshape(batch * seq, width), w_o, flat_grad
    )
    grad_merged = grad_merged_flat.reshape(batch, seq, width)
    grad_combined = split_heads(grad_merged, n_heads)
    # combined = weights @ v
    grad_weights = grad_combined @ cache.v.transpose(0, 1, 3, 2)
    grad_v = cache.weights.transpose(0, 1, 3, 2) @ grad_combined
    # Softmax Jacobian applied per row.
    grad_scores = _softmax_backward(cache.weights, grad_weights)
    d_head = width // n_heads
    grad_scores = grad_scores / np.sqrt(d_head)
    grad_q = grad_scores @ cache.k
    grad_k = grad_scores.transpose(0, 1, 3, 2) @ cache.q
    grad_q_merged = merge_heads(grad_q)
    grad_k_merged = merge_heads(grad_k)
    grad_v_merged = merge_heads(grad_v)
    grad_qkv = np.concatenate(
        [grad_q_merged, grad_k_merged, grad_v_merged], axis=-1
    ).reshape(batch * seq, 3 * width)
    flat_x = cache.x.reshape(batch * seq, d_model)
    grad_w_qkv, grad_b_qkv, grad_x_flat = linear_backward(flat_x, w_qkv, grad_qkv)
    return (
        grad_w_qkv,
        grad_b_qkv,
        grad_w_o,
        grad_b_o,
        grad_x_flat.reshape(batch, seq, d_model),
    )


def _softmax_backward(weights: Array, grad_weights: Array) -> Array:
    """Backward through softmax on the last axis."""
    # For y = softmax(z), dy/dz = diag(y) - y yᵀ.
    # grad_z_i = y_i * (grad_y_i - sum_j grad_y_j y_j)
    dotted = np.sum(grad_weights * weights, axis=-1, keepdims=True)
    return weights * (grad_weights - dotted)
