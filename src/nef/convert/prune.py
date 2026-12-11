"""Structured pruning: delete whole hidden units, and shrink both matrices.

A unit is scored by the L2 norm of its outgoing weights, the column of the
next layer that reads it. The units with the smallest scores are removed.
Zeros left inside a dense matrix are not pruning: the kept rows and columns
are copied into smaller arrays, so the matmul that runs is actually smaller.

The last layer is the classifier. Its outputs stay. Every ReLU layer before
it can lose units. ``fraction`` is the share removed, using ``floor`` so 10%
of 64 units removes 6, not 7. At least one unit is kept in every layer.
"""

from __future__ import annotations

import numpy as np

from nef.nn.mlp import MLPParameters, layer_activations

Array = np.ndarray


def structured_prune(params: MLPParameters, fraction: float) -> MLPParameters:
    """Return a smaller network. ``params`` is not modified."""
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"fraction must lie in [0, 1), got {fraction}")
    activations = layer_activations(params)
    keep: dict[int, Array] = {}
    for index, activation in enumerate(activations[:-1]):
        if activation != "relu":
            continue
        outgoing = params.weights[index + 1]
        scores = np.linalg.norm(outgoing, axis=0)
        keep[index] = _units_to_keep(scores, fraction)

    weights = []
    biases = []
    for index, (weight, bias) in enumerate(zip(params.weights, params.biases)):
        rows = keep[index] if index in keep else slice(None)
        columns = keep[index - 1] if index - 1 in keep else slice(None)
        weights.append(np.array(weight[rows][:, columns], copy=True))
        biases.append(np.array(bias[rows], copy=True))
    return MLPParameters(tuple(weights), tuple(biases), activations=params.activations)


def _units_to_keep(scores: Array, fraction: float) -> Array:
    count = scores.shape[0]
    remove = int(np.floor(fraction * count))
    keep_count = count - remove
    if keep_count < 1:
        raise ValueError(f"pruning fraction {fraction} would remove every unit")
    # Highest outgoing norm first. Equal norms keep the lower index.
    order = np.lexsort((np.arange(count), -scores))
    return np.sort(order[:keep_count])
