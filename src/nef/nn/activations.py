"""Elementwise nonlinearities and the softmax that turns logits into probabilities.

ReLU is the same rule as the single neuron, applied to every pre-activation in
a layer. Softmax is only used on the final logits.
"""

from __future__ import annotations

import numpy as np

Array = np.ndarray


def relu(z: Array | float) -> Array | float:
    """Return max(z, 0), elementwise.

    A scalar input returns a Python float, so the one-neuron examples stay
    scalars. A vector or matrix returns an array of the same shape.
    """
    value = np.asarray(z, dtype=np.float64)
    out = np.maximum(value, 0.0)
    if out.ndim == 0:
        return float(out)
    return out


def relu_grad(z: Array) -> Array:
    """Return d(relu)/dz, elementwise.

    The derivative is 1 where z is positive and 0 where z is negative. At
    exactly 0 the subgradient is defined to be 0. This is a local factor for
    the chain rule. Wiring it through the whole network is module 1.8.
    """
    value = np.asarray(z, dtype=np.float64)
    if value.ndim == 0:
        raise ValueError(
            "relu_grad expects the pre-activations of a layer, "
            f"got a scalar {value}"
        )
    return (value > 0.0).astype(np.float64)


def softmax(logits: Array) -> Array:
    """Return probabilities along the last axis.

    Parameters
    ----------
    logits : (batch, classes)
        One row of raw scores per example.

    Returns
    -------
    (batch, classes)
        Each row is positive and sums to 1.

    Subtracting the row max before the exponential keeps a large logit from
    overflowing. The subtraction does not change the result, because
    multiplying every exponential by the same positive constant cancels in
    the denominator.
    """
    scores = _as_logit_matrix(logits)
    shifted = scores - np.max(scores, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)


def _as_logit_matrix(logits: Array) -> Array:
    scores = np.asarray(logits, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError(
            "logits must have shape (batch, classes); one example is (1, classes), "
            f"got {scores.shape}"
        )
    if scores.shape[0] == 0 or scores.shape[1] == 0:
        raise ValueError(f"logits must contain at least one example and class, got {scores.shape}")
    return scores
