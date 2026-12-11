"""The version-1 multilayer perceptron.

Fashion-MNIST images are 28 by 28, so each example is 784 numbers. Two hidden
layers of 128 and 64 ReLU units feed 10 logits, one per clothing class. The
parameters are created here and then treated as the object a later conversion
will copy. Nothing in this module updates them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nef.nn.activations import relu, softmax
from nef.nn.linear import linear

Array = np.ndarray

INPUT_SIZE = 784
HIDDEN_SIZES = (128, 64)
OUTPUT_SIZE = 10


def layer_sizes() -> tuple[int, ...]:
    """Return the width of each representation, including input and output."""
    return (INPUT_SIZE, *HIDDEN_SIZES, OUTPUT_SIZE)


@dataclass(frozen=True)
class MLPParameters:
    """Weights and biases of a stack of linear layers.

    ``weights[i]`` has shape ``(out_features, in_features)``. ``biases[i]`` has
    shape ``(out_features,)``. Hidden layers are every layer except the last.
    The arrays are copied to float64 at construction so later in-place changes
    to the caller's arrays do not change this network.
    """

    weights: tuple[Array, ...]
    biases: tuple[Array, ...]
    activations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.weights) == 0:
            raise ValueError("an MLP needs at least one linear layer")
        if len(self.weights) != len(self.biases):
            raise ValueError(
                f"got {len(self.weights)} weight matrices and {len(self.biases)} biases"
            )
        weights: list[Array] = []
        biases: list[Array] = []
        previous_out: int | None = None
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            weight = np.array(weight, dtype=np.float64, copy=True, order="C")
            bias = np.array(bias, dtype=np.float64, copy=True, order="C")
            if weight.ndim != 2 or bias.ndim != 1 or weight.shape[0] != bias.shape[0]:
                raise ValueError(
                    f"layer {index} must have w (out, in) and b (out,), "
                    f"got w {weight.shape} and b {bias.shape}"
                )
            if previous_out is not None and weight.shape[1] != previous_out:
                raise ValueError(
                    f"layer {index} expects {previous_out} inputs, got w {weight.shape}"
                )
            previous_out = int(weight.shape[0])
            weights.append(weight)
            biases.append(bias)
        object.__setattr__(self, "weights", tuple(weights))
        object.__setattr__(self, "biases", tuple(biases))
        if len(self.activations) == 0:
            object.__setattr__(self, "activations", ())
        else:
            activations = tuple(self.activations)
            if len(activations) != len(weights):
                raise ValueError(
                    f"got {len(activations)} activations for {len(weights)} layers"
                )
            unknown = [name for name in activations if name not in {"relu", "identity"}]
            if unknown:
                raise ValueError(f"activations must be 'relu' or 'identity', got {unknown}")
            object.__setattr__(self, "activations", activations)


@dataclass(frozen=True)
class ForwardResult:
    """Everything the forward pass computed, from the input to the probabilities.

    ``pre_activations[i]`` is the linear output of layer i, before ReLU.
    ``hidden_activations[i]`` is ReLU of that output, and it is the input of
    the next layer. The last layer has no ReLU: its pre-activation is
    ``logits``, and ``probabilities`` is the softmax of those logits.
    """

    probabilities: Array
    logits: Array
    pre_activations: tuple[Array, ...]
    hidden_activations: tuple[Array, ...]


def initialize_parameters(sizes: tuple[int, ...], seed: int) -> MLPParameters:
    """Create a stack of linear layers with a deterministic seed.

    ``sizes`` includes the input width and the output width, for example
    ``(784, 128, 64, 10)``. Hidden weights use He initialization: each entry
    is drawn from a normal distribution with variance ``2 / fan_in``. ReLU
    zeroes every negative pre-activation, and that extra factor of 2 keeps
    the variance of the remaining activations from shrinking layer by layer.

    The last layer is read by softmax rather than by ReLU, so its weights use
    Xavier initialization: variance ``2 / (fan_in + fan_out)``. Biases start
    at zero.
    """
    if len(sizes) < 2:
        raise ValueError(f"sizes must include an input and an output width, got {sizes}")
    if any(size <= 0 for size in sizes):
        raise ValueError(f"sizes must be positive, got {sizes}")
    rng = np.random.default_rng(seed)
    weights: list[Array] = []
    biases: list[Array] = []
    last_layer = len(sizes) - 2
    for layer_index, (fan_in, fan_out) in enumerate(zip(sizes, sizes[1:])):
        if layer_index < last_layer:
            std = np.sqrt(2.0 / fan_in)
        else:
            std = np.sqrt(2.0 / (fan_in + fan_out))
        weights.append(rng.normal(0.0, std, size=(fan_out, fan_in)))
        biases.append(np.zeros(fan_out, dtype=np.float64))
    return MLPParameters(tuple(weights), tuple(biases))


def initialize_mlp(seed: int) -> MLPParameters:
    """Create the Fashion-MNIST network, 784 → 128 → 64 → 10."""
    return initialize_parameters(layer_sizes(), seed)


def layer_activations(params: MLPParameters) -> tuple[str, ...]:
    """Return ``relu`` or ``identity`` for every layer.

    An empty ``activations`` field means the original MLP rule: ReLU after
    every layer except the last. The last layer's output is the logits.
    Low-rank factors set the field explicitly, because the thin map that
    produces the rank has no ReLU of its own.
    """
    if params.activations:
        return params.activations
    last = len(params.weights) - 1
    return tuple("identity" if index == last else "relu" for index in range(last + 1))


def count_parameters(params: MLPParameters) -> int:
    """Return the number of stored weights and biases."""
    return sum(array.size for array in params.weights) + sum(array.size for array in params.biases)


def parameter_bytes(params: MLPParameters) -> int:
    """Return the bytes occupied by the float64 weights and biases."""
    return sum(array.nbytes for array in params.weights) + sum(array.nbytes for array in params.biases)


def dominant_flops(params: MLPParameters) -> int:
    """Return multiply-add FLOPs for one example.

    A product of shape ``(out, in)`` costs ``2 * out * in`` FLOPs. Bias adds
    are not counted. This is a theoretical count of the matmuls that actually
    run, including the two thin factors of a low-rank layer.
    """
    return sum(2 * weight.shape[0] * weight.shape[1] for weight in params.weights)


def forward(x: Array, params: MLPParameters) -> ForwardResult:
    """Push a batch through every layer and return class probabilities.

    Parameters
    ----------
    x : (batch, in_features)
        Inputs to the first layer. For the Fashion-MNIST network this is
        ``(batch, 784)``.
    params :
        Layers in order. Hidden pre-activations pass through ReLU. The last
        pre-activation is left linear and then normalized with softmax.
    """
    current = np.asarray(x, dtype=np.float64)
    if current.ndim != 2:
        raise ValueError(f"x must have shape (batch, features), got {current.shape}")
    expected_features = params.weights[0].shape[1]
    if current.shape[1] != expected_features:
        raise ValueError(
            f"x has {current.shape[1]} features and the first layer expects {expected_features}"
        )
    if current.shape[0] == 0:
        raise ValueError("forward expects at least one example")

    pre_activations: list[Array] = []
    hidden_activations: list[Array] = []
    last_layer = len(params.weights) - 1
    activations = layer_activations(params)
    for layer_index, (weight, bias) in enumerate(zip(params.weights, params.biases)):
        pre_activation = linear(current, weight, bias)
        pre_activations.append(pre_activation)
        if activations[layer_index] == "relu":
            current = np.asarray(relu(pre_activation), dtype=np.float64)
        else:
            current = pre_activation
        if layer_index < last_layer:
            hidden_activations.append(current)
    logits = current
    return ForwardResult(
        probabilities=softmax(logits),
        logits=logits,
        pre_activations=tuple(pre_activations),
        hidden_activations=tuple(hidden_activations),
    )
