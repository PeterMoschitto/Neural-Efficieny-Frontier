"""Dense or factored feed-forward stacks for one transformer block."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nef.nn.linear import linear, linear_backward
from nef.transformer.ops import gelu, gelu_backward

Array = np.ndarray


@dataclass(frozen=True)
class FFNParameters:
    """One FFN as an ordered list of linears and the activation after each.

    Dense baseline: two maps with activations ``("gelu", "identity")``.
    Explicit factors: four maps with
    ``("identity", "gelu", "identity", "identity")`` — GELU only after the
    expand pair, never between the two factors of one matrix.
    """

    weights: tuple[Array, ...]
    biases: tuple[Array, ...]
    activations: tuple[str, ...]

    def __post_init__(self) -> None:
        if not (len(self.weights) == len(self.biases) == len(self.activations)):
            raise ValueError("FFN weights, biases, and activations must match")
        if len(self.weights) == 0:
            raise ValueError("FFN needs at least one linear map")
        allowed = {"gelu", "identity"}
        unknown = [name for name in self.activations if name not in allowed]
        if unknown:
            raise ValueError(f"FFN activation must be gelu or identity, got {unknown}")
        weights = tuple(np.array(w, dtype=np.float64, copy=True) for w in self.weights)
        biases = tuple(np.array(b, dtype=np.float64, copy=True) for b in self.biases)
        for index, (weight, bias) in enumerate(zip(weights, biases)):
            if weight.ndim != 2 or bias.shape != (weight.shape[0],):
                raise ValueError(
                    f"FFN map {index} must have w (out, in) and b (out,), "
                    f"got {weight.shape} and {bias.shape}"
                )
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "biases", biases)
        object.__setattr__(self, "activations", tuple(self.activations))

    @property
    def is_factored(self) -> bool:
        return len(self.weights) == 4

    @property
    def expand_out(self) -> int:
        """Width after the expand path (input to the project path)."""
        if self.is_factored:
            return int(self.weights[1].shape[0])
        return int(self.weights[0].shape[0])


def dense_ffn(w_ff1: Array, b_ff1: Array, w_ff2: Array, b_ff2: Array) -> FFNParameters:
    return FFNParameters(
        (w_ff1, w_ff2),
        (b_ff1, b_ff2),
        ("gelu", "identity"),
    )


def factor_matrix(weight: Array, bias: Array, fraction: float) -> tuple[Array, Array, Array]:
    """Return ``(A, B, bias_on_B)`` for ``W ≈ B @ A``, or one dense map if full rank.

    When the rank does not shrink, returns a single-factor sentinel: ``A`` is
    the original weight, ``B`` is None.
    """
    out_features, in_features = weight.shape
    full_rank = min(out_features, in_features)
    rank = max(1, int(np.floor(fraction * full_rank)))
    if rank >= full_rank:
        return np.array(weight, copy=True), None, np.array(bias, copy=True)
    left, singular, right = np.linalg.svd(weight, full_matrices=False)
    # W ≈ U[:, :r] @ diag(S[:r]) @ Vt[:r, :] = B @ A
    a = singular[:rank, None] * right[:rank, :]
    b = left[:, :rank]
    return a, b, np.array(bias, copy=True)


def factor_ffn(ffn: FFNParameters, fraction: float) -> FFNParameters:
    """Build explicit thin factors for a dense two-map FFN."""
    if len(ffn.weights) != 2:
        raise ValueError("factor_ffn expects a dense two-map FFN")
    if ffn.activations != ("gelu", "identity"):
        raise ValueError(f"unexpected dense activations {ffn.activations}")
    a1, b1, bias1 = factor_matrix(ffn.weights[0], ffn.biases[0], fraction)
    a2, b2, bias2 = factor_matrix(ffn.weights[1], ffn.biases[1], fraction)
    if b1 is None and b2 is None:
        return dense_ffn(a1, bias1, a2, bias2)
    if b1 is None or b2 is None:
        # One side was already full rank. Keep that side dense and factor the other.
        if b1 is None:
            return FFNParameters(
                (a1, a2, b2),
                (bias1, np.zeros(a2.shape[0], dtype=np.float64), bias2),
                ("gelu", "identity", "identity"),
            )
        return FFNParameters(
            (a1, b1, a2),
            (np.zeros(a1.shape[0], dtype=np.float64), bias1, bias2),
            ("identity", "gelu", "identity"),
        )
    return FFNParameters(
        (a1, b1, a2, b2),
        (
            np.zeros(a1.shape[0], dtype=np.float64),
            bias1,
            np.zeros(a2.shape[0], dtype=np.float64),
            bias2,
        ),
        ("identity", "gelu", "identity", "identity"),
    )


def assert_no_gelu_between_paired_factors(ffn: FFNParameters) -> None:
    """Fail if GELU sits between the two factors of one SVD pair."""
    if ffn.activations == ("identity", "gelu", "identity", "identity"):
        return
    if ffn.activations == ("gelu", "identity"):
        return
    # Partially factored forms still must not put gelu between A and B of one pair.
    if "gelu" in ffn.activations:
        gelu_at = ffn.activations.index("gelu")
        # After first of a pair is OK only when that first map is the expand output.
        if gelu_at == 0 and len(ffn.weights) >= 2:
            return
        if gelu_at == 1 and ffn.activations[0] == "identity":
            return
        raise AssertionError(f"unexpected FFN activations {ffn.activations}")


def ffn_forward(x_flat: Array, ffn: FFNParameters) -> tuple[Array, list[Array], list[Array]]:
    """Run the FFN on ``(batch*seq, d_model)``. Returns output, pres, posts."""
    current = x_flat
    pres: list[Array] = []
    posts: list[Array] = []
    for weight, bias, activation in zip(ffn.weights, ffn.biases, ffn.activations):
        pre = linear(current, weight, bias)
        pres.append(pre)
        if activation == "gelu":
            current = gelu(pre)
        else:
            current = pre
        posts.append(current)
    return current, pres, posts


def ffn_backward(
    grad_out_flat: Array,
    ffn: FFNParameters,
    inputs_flat: Array,
    posts: list[Array],
) -> tuple[list[Array], list[Array], Array]:
    """Return ``(grad_weights, grad_biases, grad_input)``."""
    grad = grad_out_flat
    grad_weights: list[Array] = []
    grad_biases: list[Array] = []
    # posts[i] is the input to layer i+1; posts[-1] is the FFN output.
    # Input to layer 0 is inputs_flat; input to layer i is posts[i-1].
    for index in reversed(range(len(ffn.weights))):
        layer_input = inputs_flat if index == 0 else posts[index - 1]
        pre = None
        # Recover pre-activation: if activation was gelu, posts[index] = gelu(pre).
        if ffn.activations[index] == "gelu":
            # Need pre for gelu_backward. Reconstruct from layer_input.
            pre = linear(layer_input, ffn.weights[index], ffn.biases[index])
            grad = gelu_backward(pre, grad)
        grad_w, grad_b, grad = linear_backward(layer_input, ffn.weights[index], grad)
        grad_weights.append(grad_w)
        grad_biases.append(grad_b)
    grad_weights.reverse()
    grad_biases.reverse()
    return grad_weights, grad_biases, grad


def ffn_flops(ffn: FFNParameters, seq: int) -> int:
    total = 0
    for weight in ffn.weights:
        total += seq * 2 * weight.shape[0] * weight.shape[1]
    return total


def ffn_parameter_arrays(ffn: FFNParameters) -> list[Array]:
    arrays: list[Array] = []
    for weight, bias in zip(ffn.weights, ffn.biases):
        arrays.append(np.array(weight, copy=True))
        arrays.append(np.array(bias, copy=True))
    return arrays


def ffn_from_arrays(arrays: list[Array], activations: tuple[str, ...]) -> tuple[FFNParameters, list[Array]]:
    """Consume ``2 * len(activations)`` arrays and return FFN plus remainder."""
    needed = 2 * len(activations)
    if len(arrays) < needed:
        raise ValueError(f"need {needed} arrays for FFN, got {len(arrays)}")
    weights = []
    biases = []
    consumed = arrays[:needed]
    rest = arrays[needed:]
    for index in range(len(activations)):
        weights.append(consumed[2 * index])
        biases.append(consumed[2 * index + 1])
    return FFNParameters(tuple(weights), tuple(biases), activations), rest
