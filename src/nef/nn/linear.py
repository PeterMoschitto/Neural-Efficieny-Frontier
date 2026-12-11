"""One dense layer: many weighted sums, one per output unit.

A single neuron computes ``z = w · x + b`` for one example. This layer computes
that sum for every example in a batch and every output unit. The weight matrix
is stored as ``(out_features, in_features)``, so each row is one neuron's
weight vector.
"""

from __future__ import annotations

import numpy as np

Array = np.ndarray


def linear(x: Array, w: Array, b: Array) -> Array:
    """Return Y = X Wᵀ + b.

    Parameters
    ----------
    x : (batch, in_features)
        One row per example. A single example has shape ``(1, in_features)``.
    w : (out_features, in_features)
        One row per output unit.
    b : (out_features,)
        One bias per output unit, added to every row.

    Returns
    -------
    (batch, out_features)
        The pre-activations of this layer.
    """
    inputs, weights, bias = _as_layer_arguments(x, w, b)
    return inputs @ weights.T + bias


def linear_backward(x: Array, w: Array, grad_y: Array) -> tuple[Array, Array, Array]:
    """Return the gradients of a scalar loss through Y = X Wᵀ + b.

    Parameters
    ----------
    x : (batch, in_features)
        The inputs that produced Y.
    w : (out_features, in_features)
        The weights that produced Y.
    grad_y : (batch, out_features)
        ∂L/∂Y for the scalar loss L. Any averaging over the batch already
        lives in this tensor. This function sums across the batch; it does
        not divide by the batch size again.

    Returns
    -------
    grad_w : (out_features, in_features)
        ∂L/∂W = (∂L/∂Y)ᵀ X.
    grad_b : (out_features,)
        ∂L/∂b, the sum of ∂L/∂Y over the batch.
    grad_x : (batch, in_features)
        ∂L/∂X = (∂L/∂Y) W.
    """
    weights_preview = np.asarray(w, dtype=np.float64)
    if weights_preview.ndim != 2:
        raise ValueError(
            "w must have shape (out_features, in_features), "
            f"got {weights_preview.shape}"
        )
    inputs, weights, _bias = _as_layer_arguments(
        x, weights_preview, np.zeros(weights_preview.shape[0])
    )
    upstream = np.asarray(grad_y, dtype=np.float64)
    if upstream.shape != (inputs.shape[0], weights.shape[0]):
        raise ValueError(
            "grad_y must have shape (batch, out_features) = "
            f"{(inputs.shape[0], weights.shape[0])}, got {upstream.shape}"
        )
    grad_w = upstream.T @ inputs
    grad_b = np.sum(upstream, axis=0)
    grad_x = upstream @ weights
    return grad_w, grad_b, grad_x


def _as_layer_arguments(x: Array, w: Array, b: Array) -> tuple[Array, Array, Array]:
    inputs = np.asarray(x, dtype=np.float64)
    weights = np.asarray(w, dtype=np.float64)
    bias = np.asarray(b, dtype=np.float64)
    if inputs.ndim != 2 or weights.ndim != 2 or bias.ndim != 1:
        raise ValueError(
            "linear expects x (batch, in), w (out, in), b (out,), "
            f"got x {inputs.shape}, w {weights.shape}, b {bias.shape}"
        )
    if weights.shape[1] != inputs.shape[1]:
        raise ValueError(
            "w's in_features must match x's columns, "
            f"got w {weights.shape} and x {inputs.shape}"
        )
    if bias.shape != (weights.shape[0],):
        raise ValueError(
            "b must have one entry per output unit, "
            f"got b {bias.shape} for w {weights.shape}"
        )
    if inputs.shape[0] == 0:
        raise ValueError("linear expects at least one example")
    return inputs, weights, bias
