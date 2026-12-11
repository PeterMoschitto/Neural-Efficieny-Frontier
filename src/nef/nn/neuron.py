"""A single artificial neuron.

One unit turns a vector into a scalar pre-activation, then an activation
turns that scalar into the unit's output. A layer of these units is
:func:`nef.nn.linear.linear`: the weight vector becomes one row of a matrix,
and one example becomes one row of a batch.
"""

from __future__ import annotations

import numpy as np

from nef.nn.activations import relu as relu_value

Array = np.ndarray


def pre_activation(x: Array, w: Array, b: float) -> float:
    """Return z = w·x + b for one example.

    Parameters
    ----------
    x : (features,)
        One input vector.
    w : (features,)
        One weight vector, the same length as ``x``.
    b :
        Bias, added after the dot product.

    Returns
    -------
    float
        The pre-activation z. This is not an activation output.
    """
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if x.ndim != 1 or w.ndim != 1:
        raise ValueError(
            "pre_activation expects one example and one weight vector, "
            f"each with ndim 1, got x.shape={x.shape} and w.shape={w.shape}"
        )
    if x.shape != w.shape:
        raise ValueError(
            f"x and w must have the same shape, got {x.shape} and {w.shape}"
        )
    return float(np.dot(w, x) + np.float64(b))


def relu(z: float) -> float:
    """Return max(z, 0) for one unit.

    The layer form is :func:`nef.nn.activations.relu`. It uses this same rule
    on every entry of a pre-activation matrix. Passing a vector here is
    rejected so a single unit stays a scalar.
    """
    value = np.asarray(z, dtype=np.float64)
    if value.ndim != 0:
        raise ValueError(
            "neuron.relu expects a scalar pre-activation; "
            "use nef.nn.activations.relu for a layer"
        )
    return float(relu_value(z))
