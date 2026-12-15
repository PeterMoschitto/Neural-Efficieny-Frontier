"""GELU and LayerNorm used by the patch transformer."""

from __future__ import annotations

import numpy as np

Array = np.ndarray


def gelu(x: Array) -> Array:
    """Gaussian Error Linear Unit, tanh approximation.

    ``0.5 x (1 + tanh(√(2/π) (x + 0.044715 x³)))``.
    """
    values = np.asarray(x, dtype=np.float64)
    return 0.5 * values * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (values + 0.044715 * values**3)))


def gelu_backward(x: Array, grad_y: Array) -> Array:
    """∂L/∂x through the tanh GELU approximation."""
    values = np.asarray(x, dtype=np.float64)
    upstream = np.asarray(grad_y, dtype=np.float64)
    inner = np.sqrt(2.0 / np.pi) * (values + 0.044715 * values**3)
    tanh_inner = np.tanh(inner)
    # d/dx tanh(inner) = (1 - tanh²) * d(inner)/dx
    d_inner = np.sqrt(2.0 / np.pi) * (1.0 + 3.0 * 0.044715 * values**2)
    d_tanh = (1.0 - tanh_inner**2) * d_inner
    return upstream * (0.5 * (1.0 + tanh_inner) + 0.5 * values * d_tanh)


def layer_norm(
    x: Array,
    weight: Array,
    bias: Array,
    eps: float = 1e-5,
) -> tuple[Array, Array, Array]:
    """Normalize over the last axis. Returns ``(y, mean, inv_std)`` for backward."""
    values = np.asarray(x, dtype=np.float64)
    scale = np.asarray(weight, dtype=np.float64)
    shift = np.asarray(bias, dtype=np.float64)
    if values.shape[-1] != scale.shape[0] or scale.shape != shift.shape:
        raise ValueError(
            f"LayerNorm expects weight/bias ({values.shape[-1]},), "
            f"got {scale.shape} and {shift.shape}"
        )
    mean = np.mean(values, axis=-1, keepdims=True)
    centered = values - mean
    var = np.mean(centered**2, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    normalized = centered * inv_std
    return normalized * scale + shift, mean, inv_std


def layer_norm_backward(
    x: Array,
    weight: Array,
    grad_y: Array,
    mean: Array,
    inv_std: Array,
) -> tuple[Array, Array, Array]:
    """Return ``(grad_weight, grad_bias, grad_x)`` for LayerNorm."""
    values = np.asarray(x, dtype=np.float64)
    scale = np.asarray(weight, dtype=np.float64)
    upstream = np.asarray(grad_y, dtype=np.float64)
    centered = values - mean
    normalized = centered * inv_std
    # Sum over all axes except the feature axis.
    reduce_axes = tuple(range(normalized.ndim - 1))
    grad_weight = np.sum(upstream * normalized, axis=reduce_axes)
    grad_bias = np.sum(upstream, axis=reduce_axes)
    grad_normalized = upstream * scale
    features = values.shape[-1]
    grad_centered = grad_normalized * inv_std
    grad_var = np.sum(grad_normalized * centered * (-0.5) * inv_std**3, axis=-1, keepdims=True)
    grad_mean = (
        np.sum(-grad_centered, axis=-1, keepdims=True)
        + grad_var * np.mean(-2.0 * centered, axis=-1, keepdims=True)
    )
    grad_x = grad_centered + grad_var * 2.0 * centered / features + grad_mean / features
    return grad_weight, grad_bias, grad_x
