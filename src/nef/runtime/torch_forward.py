"""Build a float64 PyTorch module from converted NumPy parameters.

The version-1 parity module assumed ReLU on every hidden layer. Low-rank
factors insert an identity map, so this builder reads
:func:`~nef.nn.mlp.layer_activations` and applies ReLU only where that
tuple says so.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch import nn

from nef.convert.grid import Configuration
from nef.convert.int8 import Int8Network
from nef.nn.mlp import MLPParameters, layer_activations

Array = np.ndarray
Predict = Callable[[Array], Array]


class TorchMLP(nn.Module):
    """A stack of linear layers with an activation after each one."""

    def __init__(self, sizes: tuple[int, ...], activations: tuple[str, ...]) -> None:
        super().__init__()
        if len(sizes) < 2:
            raise ValueError(f"sizes must include an input and an output width, got {sizes}")
        if len(activations) != len(sizes) - 1:
            raise ValueError(
                f"got {len(activations)} activations for {len(sizes) - 1} layers"
            )
        for activation in activations:
            if activation not in ("relu", "identity"):
                raise ValueError(f"activation must be relu or identity, got {activation}")
        self.activations = activations
        self.layers = nn.ModuleList(
            nn.Linear(fan_in, fan_out, bias=True) for fan_in, fan_out in zip(sizes, sizes[1:])
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer, activation in zip(self.layers, self.activations, strict=True):
            x = layer(x)
            if activation == "relu":
                x = torch.relu(x)
        return x


def module_from_parameters(params: MLPParameters) -> TorchMLP:
    """Copy NumPy weights into a float64 module. Memory is not shared."""
    activations = layer_activations(params)
    sizes = (params.weights[0].shape[1],) + tuple(weight.shape[0] for weight in params.weights)
    module = TorchMLP(sizes, activations).double()
    with torch.no_grad():
        for layer, weight, bias in zip(module.layers, params.weights, params.biases, strict=True):
            layer.weight.copy_(torch.from_numpy(np.ascontiguousarray(weight)))
            layer.bias.copy_(torch.from_numpy(np.ascontiguousarray(bias)))
    return module


def predict_torch_float(params: MLPParameters) -> Predict:
    """Return a probability function that runs the float64 module on CPU."""
    module = module_from_parameters(params)
    module.eval()

    def predict(x: Array, _module=module) -> Array:
        inputs = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64))
        with torch.no_grad():
            logits = _module(inputs)
            probabilities = torch.softmax(logits, dim=1)
        return probabilities.detach().cpu().numpy()

    return predict


def predict_torch_int8_scaled(network: Int8Network) -> Predict:
    """Return the scaled INT8 path, float accumulation, matching NumPy."""
    codes = [
        torch.from_numpy(np.ascontiguousarray(layer)).to(torch.int8)
        for layer in network.quantized
    ]
    scales = [
        torch.from_numpy(np.ascontiguousarray(scale, dtype=np.float64))
        for scale in network.scales
    ]
    biases = [
        torch.from_numpy(np.ascontiguousarray(bias, dtype=np.float64))
        for bias in network.biases
    ]
    activations = network.activations

    def predict(x: Array) -> Array:
        current = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64))
        with torch.no_grad():
            for weight, scale, bias, activation in zip(
                codes, scales, biases, activations, strict=True
            ):
                product = current @ weight.to(torch.float64).T
                current = product * scale + bias
                if activation == "relu":
                    current = torch.relu(current)
            probabilities = torch.softmax(current, dim=1)
        return probabilities.detach().cpu().numpy()

    return predict


def predict_configuration_torch(config: Configuration) -> Predict:
    """Return the PyTorch probability function for one configuration."""
    if config.forward_path == "scaled":
        if config.int8 is None:
            raise ValueError(f"{config.name} uses the scaled path and has no INT8 weights")
        return predict_torch_int8_scaled(config.int8)
    return predict_torch_float(config.params)


def logits_torch(params: MLPParameters, x: Array) -> Array:
    """Return logits for tests that compare against the NumPy forward."""
    module = module_from_parameters(params)
    module.eval()
    inputs = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64))
    with torch.no_grad():
        return module(inputs).detach().cpu().numpy()
