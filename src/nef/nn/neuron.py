"""A single artificial neuron.

One unit turns a vector into a scalar pre-activation, then an activation
turns that scalar into the unit's output. Batches and weight matrices are
module 1.2; this function refuses them instead of guessing an orientation.
"""

from __future__ import annotations

import numpy as np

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
    """Return max(z, 0).

    The value at exactly 0 is 0. The subgradient used in backprop is defined
    in module 1.8; it is not part of this function.
    """
    return float(np.maximum(np.float64(z), 0.0))
