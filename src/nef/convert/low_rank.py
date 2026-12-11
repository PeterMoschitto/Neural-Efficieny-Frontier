"""Replace a weight matrix by the top singular components, as two thin maps.

For a matrix of shape ``(out, in)`` and a kept fraction of its smaller side,

    r = max(1, floor(fraction * min(out, in))).

When ``r`` is already the full rank, the layer stays dense. Otherwise

    W ≈ B A

with ``A`` shaped ``(r, in)`` and ``B`` shaped ``(out, r)``. The forward pass
multiplies by ``A`` with no activation, then by ``B`` with the activation the
original layer had. The bias stays on ``B``. There is no ReLU between the
factors, because the pair is still one linear map.
"""

from __future__ import annotations

import numpy as np

from nef.nn.mlp import MLPParameters, layer_activations

Array = np.ndarray


def low_rank(
    params: MLPParameters,
    fraction: float,
    *,
    layer: int | None = None,
) -> MLPParameters:
    """Factor every chosen layer whose rank actually shrinks. ``params`` is not modified.

    ``layer=None`` considers every layer, which is the version-1 grid. An index
    factors only that matrix and copies the others unchanged.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must lie in (0, 1], got {fraction}")
    source = layer_activations(params)
    if layer is not None and (layer < 0 or layer >= len(source)):
        raise ValueError(f"layer must be in 0..{len(source) - 1}, got {layer}")
    weights = []
    biases = []
    activations = []
    for index, (weight, bias, activation) in enumerate(
        zip(params.weights, params.biases, source)
    ):
        if layer is not None and index != layer:
            weights.append(np.array(weight, copy=True))
            biases.append(np.array(bias, copy=True))
            activations.append(activation)
            continue
        factors = _factor(weight, bias, activation, fraction)
        for factor_weight, factor_bias, factor_activation in factors:
            weights.append(factor_weight)
            biases.append(factor_bias)
            activations.append(factor_activation)
    return MLPParameters(tuple(weights), tuple(biases), activations=tuple(activations))


def _factor(
    weight: Array, bias: Array, activation: str, fraction: float
) -> tuple[tuple[Array, Array, str], ...]:
    out_features, in_features = weight.shape
    full_rank = min(out_features, in_features)
    rank = max(1, int(np.floor(fraction * full_rank)))
    if rank >= full_rank:
        return ((np.array(weight, copy=True), np.array(bias, copy=True), activation),)
    left, singular, right = np.linalg.svd(weight, full_matrices=False)
    # W ≈ U[:, :r] @ diag(S[:r]) @ Vt[:r, :] = B @ A.
    input_factor = singular[:rank, None] * right[:rank, :]
    output_factor = left[:, :rank]
    return (
        (input_factor, np.zeros(rank, dtype=np.float64), "identity"),
        (output_factor, np.array(bias, copy=True), activation),
    )
