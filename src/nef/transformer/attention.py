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
    """``(batch, seq, d_model)`` → ``(batch, n_heads, seq, d_head)``."""
    batch, seq, d_model = x.shape
    if d_model % n_heads != 0:
        raise ValueError(f"d_model {d_model} is not divisible by n_heads {n_heads}")
    d_head = d_model // n_heads
    return x.reshape(batch, seq, n_heads, d_head).transpose(0, 2, 1, 3)


def merge_heads(x: Array) -> Array:
    """``(batch, n_heads, seq, d_head)`` → ``(batch, seq, d_model)``."""
    batch, n_heads, seq, d_head = x.shape
    return x.transpose(0, 2, 1, 3).reshape(batch, seq, n_heads * d_head)


def attention_forward(
    x: Array,
    w_qkv: Array,
    b_qkv: Array,
    w_o: Array,
    b_o: Array,
    n_heads: int,
) -> tuple[Array, AttentionCache]:
    """Return attention output and the cache for backward.

    ``x`` is ``(batch, seq, d_model)``. Q, K, and V are produced by one
    fused linear map of shape ``(3 * d_model, d_model)``.
    """
    batch, seq, d_model = x.shape
    flat = x.reshape(batch * seq, d_model)
    qkv = linear(flat, w_qkv, b_qkv).reshape(batch, seq, 3, d_model)
    q = split_heads(qkv[:, :, 0, :], n_heads)
    k = split_heads(qkv[:, :, 1, :], n_heads)
    v = split_heads(qkv[:, :, 2, :], n_heads)
    d_head = d_model // n_heads
    scores = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(d_head)
    # Softmax over the key axis.
    weights = softmax(scores.reshape(-1, seq)).reshape(batch, n_heads, seq, seq)
    combined = weights @ v
    merged = merge_heads(combined)
    out = linear(merged.reshape(batch * seq, d_model), w_o, b_o).reshape(batch, seq, d_model)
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
    flat_grad, = (grad_out.reshape(batch * seq, d_model),)
    merged = cache.combined
    grad_w_o, grad_b_o, grad_merged_flat = linear_backward(
        merged.reshape(batch * seq, d_model), w_o, flat_grad
    )
    grad_merged = grad_merged_flat.reshape(batch, seq, d_model)
    grad_combined = split_heads(grad_merged, n_heads)
    # combined = weights @ v
    grad_weights = grad_combined @ cache.v.transpose(0, 1, 3, 2)
    grad_v = cache.weights.transpose(0, 1, 3, 2) @ grad_combined
    # Softmax Jacobian applied per row.
    grad_scores = _softmax_backward(cache.weights, grad_weights)
    d_head = d_model // n_heads
    grad_scores = grad_scores / np.sqrt(d_head)
    grad_q = grad_scores @ cache.k
    grad_k = grad_scores.transpose(0, 1, 3, 2) @ cache.q
    grad_q_merged = merge_heads(grad_q)
    grad_k_merged = merge_heads(grad_k)
    grad_v_merged = merge_heads(grad_v)
    grad_qkv = np.concatenate(
        [grad_q_merged, grad_k_merged, grad_v_merged], axis=-1
    ).reshape(batch * seq, 3 * d_model)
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
