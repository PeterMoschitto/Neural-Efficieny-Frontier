"""Weight-only symmetric INT8, one scale per output unit.

Activations stay float64. Two ways of using the stored integers are measured:

- ``dequant`` multiplies the integers by the scale first, then uses the
  ordinary float matmul.
- ``scaled`` multiplies the float activation by the integers, accumulates in
  float64, and applies the scale afterwards. Float activations have no exact
  integer product, so this path does not claim an integer accumulator. When
  the activation itself is an integer array, the sum is accumulated in int32
  and only then scaled.

A row of all zeros gets scale 1 and integer weights 0, so the code never
divides by zero. The quantized value uses the symmetric range -127..127, which
makes zero an exact code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nef.nn.activations import relu, softmax
from nef.nn.mlp import MLPParameters, ForwardResult, layer_activations

Array = np.ndarray
_INT8_MAX = 127


@dataclass(frozen=True)
class Int8Network:
    """Integer weights, per-output scales, and the float biases of the source."""

    quantized: tuple[Array, ...]
    scales: tuple[Array, ...]
    biases: tuple[Array, ...]
    activations: tuple[str, ...]

    def __post_init__(self) -> None:
        quantized: list[Array] = []
        scales: list[Array] = []
        biases: list[Array] = []
        if not self.quantized:
            raise ValueError("an INT8 network needs at least one layer")
        if not (len(self.quantized) == len(self.scales) == len(self.biases) == len(self.activations)):
            raise ValueError("INT8 layers, scales, biases, and activations must match")
        previous_out: int | None = None
        for index, (weight, scale, bias, activation) in enumerate(
            zip(self.quantized, self.scales, self.biases, self.activations)
        ):
            weight = np.array(weight, dtype=np.int8, copy=True, order="C")
            scale = np.array(scale, dtype=np.float64, copy=True)
            bias = np.array(bias, dtype=np.float64, copy=True)
            if weight.ndim != 2 or scale.shape != (weight.shape[0],) or bias.shape != (weight.shape[0],):
                raise ValueError(
                    f"layer {index} must have q (out, in), scale (out,), b (out,), "
                    f"got q {weight.shape}, scale {scale.shape}, b {bias.shape}"
                )
            if activation not in {"relu", "identity"}:
                raise ValueError(f"layer {index} activation must be relu or identity, got {activation}")
            if previous_out is not None and weight.shape[1] != previous_out:
                raise ValueError(
                    f"layer {index} expects {previous_out} inputs, got q {weight.shape}"
                )
            if np.any(scale <= 0.0):
                raise ValueError(f"layer {index} scales must be positive")
            previous_out = int(weight.shape[0])
            quantized.append(weight)
            scales.append(scale)
            biases.append(bias)
        object.__setattr__(self, "quantized", tuple(quantized))
        object.__setattr__(self, "scales", tuple(scales))
        object.__setattr__(self, "biases", tuple(biases))
        object.__setattr__(self, "activations", tuple(self.activations))


def quantize_network(params: MLPParameters) -> Int8Network:
    """Quantize every weight matrix. Biases and activations are copied unchanged."""
    quantized = []
    scales = []
    for weight in params.weights:
        codes, scale = quantize_matrix(weight)
        quantized.append(codes)
        scales.append(scale)
    return Int8Network(
        tuple(quantized),
        tuple(scales),
        params.biases,
        layer_activations(params),
    )


def quantize_matrix(weight: Array) -> tuple[Array, Array]:
    """Return ``(int8 codes, scale per output unit)`` for one weight matrix.

    ``scale = max(|row|) / 127``. The code is the clipped rounded quotient.
    Each stored weight differs from the original by at most half a scale.
    """
    values = np.asarray(weight, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"weight must have shape (out, in), got {values.shape}")
    peak = np.max(np.abs(values), axis=1)
    scale = np.where(peak == 0.0, 1.0, peak / _INT8_MAX)
    codes = np.clip(np.rint(values / scale[:, None]), -_INT8_MAX, _INT8_MAX)
    return codes.astype(np.int8), scale


def dequantize_network(network: Int8Network) -> MLPParameters:
    """Expand the integers back to float weights and run the ordinary matmul."""
    weights = tuple(
        codes.astype(np.float64) * scale[:, None]
        for codes, scale in zip(network.quantized, network.scales)
    )
    return MLPParameters(weights, network.biases, activations=network.activations)


def forward_int8(x: Array, network: Int8Network, path: str = "scaled") -> ForwardResult:
    """Run the quantized network.

    ``path='dequant'`` rebuilds float weights and uses :func:`nef.nn.mlp.forward`.
    ``path='scaled'`` applies the scale after the product with the integer
    codes. Integer activations accumulate that product in int32. Float
    activations accumulate it in float64.
    """
    if path == "dequant":
        from nef.nn.mlp import forward

        return forward(x, dequantize_network(network))
    if path != "scaled":
        raise ValueError(f"path must be 'dequant' or 'scaled', got {path}")
    current = np.asarray(x)
    if current.ndim != 2:
        raise ValueError(f"x must have shape (batch, features), got {current.shape}")
    pre_activations = []
    hidden_activations = []
    last = len(network.quantized) - 1
    for index, (codes, scale, bias) in enumerate(
        zip(network.quantized, network.scales, network.biases)
    ):
        pre_activation = _scaled_linear(current, codes, scale, bias)
        pre_activations.append(pre_activation)
        if network.activations[index] == "relu":
            current = np.asarray(relu(pre_activation), dtype=np.float64)
        else:
            current = pre_activation
        if index < last:
            hidden_activations.append(current)
    return ForwardResult(
        probabilities=softmax(current),
        logits=current,
        pre_activations=tuple(pre_activations),
        hidden_activations=tuple(hidden_activations),
    )


def stored_bytes(network: Int8Network) -> int:
    """Bytes of the int8 codes, float64 scales, and float64 biases."""
    total = 0
    for codes, scale, bias in zip(network.quantized, network.scales, network.biases):
        total += codes.nbytes + scale.nbytes + bias.nbytes
    return total


def _scaled_linear(x: Array, codes: Array, scale: Array, bias: Array) -> Array:
    if np.issubdtype(x.dtype, np.integer):
        accumulated = x.astype(np.int32) @ codes.astype(np.int32).T
        return accumulated.astype(np.float64) * scale + bias
    values = np.asarray(x, dtype=np.float64)
    # Float activations have no exact integer product. The sum is float64;
    # only the stored weights are int8. The scale is applied after the sum,
    # which is the factored form of (q * scale).
    return (values @ codes.astype(np.float64).T) * scale + bias
