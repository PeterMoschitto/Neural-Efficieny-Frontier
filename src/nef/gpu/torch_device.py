"""Build float32 PyTorch modules on a stated device from NumPy parameters."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch import nn

from nef.convert.grid import Configuration
from nef.convert.int8 import Int8Network
from nef.nn.mlp import MLPParameters, layer_activations
from nef.runtime.torch_forward import TorchMLP

Array = np.ndarray
Predict = Callable[[Array], Array]


def module_from_parameters(
    params: MLPParameters,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> TorchMLP:
    """Copy NumPy weights onto ``device`` at ``dtype``. Memory is not shared."""
    activations = layer_activations(params)
    sizes = (params.weights[0].shape[1],) + tuple(weight.shape[0] for weight in params.weights)
    module = TorchMLP(sizes, activations).to(device=device, dtype=dtype)
    with torch.no_grad():
        for layer, weight, bias in zip(module.layers, params.weights, params.biases, strict=True):
            layer.weight.copy_(
                torch.from_numpy(np.ascontiguousarray(weight)).to(device=device, dtype=dtype)
            )
            layer.bias.copy_(
                torch.from_numpy(np.ascontiguousarray(bias)).to(device=device, dtype=dtype)
            )
    return module


def predict_device_float(
    params: MLPParameters,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Predict:
    """Return a probability function that runs on ``device``."""
    module = module_from_parameters(params, device=device, dtype=dtype)
    module.eval()

    def predict(x: Array, _module=module, _device=device, _dtype=dtype) -> Array:
        inputs = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64)).to(
            device=_device, dtype=_dtype
        )
        with torch.no_grad():
            logits = _module(inputs)
            probabilities = torch.softmax(logits, dim=1)
        return probabilities.detach().cpu().numpy().astype(np.float64, copy=False)

    return predict


def predict_device_int8_scaled(
    network: Int8Network,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Predict:
    """Scaled INT8 path on ``device``: float product of int8 codes, then scale."""
    codes = [
        torch.from_numpy(np.ascontiguousarray(layer)).to(device=device, dtype=torch.int8)
        for layer in network.quantized
    ]
    scales = [
        torch.from_numpy(np.ascontiguousarray(scale, dtype=np.float64)).to(
            device=device, dtype=dtype
        )
        for scale in network.scales
    ]
    biases = [
        torch.from_numpy(np.ascontiguousarray(bias, dtype=np.float64)).to(
            device=device, dtype=dtype
        )
        for bias in network.biases
    ]
    activations = network.activations

    def predict(x: Array) -> Array:
        current = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64)).to(
            device=device, dtype=dtype
        )
        with torch.no_grad():
            for weight, scale, bias, activation in zip(
                codes, scales, biases, activations, strict=True
            ):
                product = current @ weight.to(dtype).T
                current = product * scale + bias
                if activation == "relu":
                    current = torch.relu(current)
            probabilities = torch.softmax(current, dim=1)
        return probabilities.detach().cpu().numpy().astype(np.float64, copy=False)

    return predict


def predict_configuration_device(
    config: Configuration,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Predict:
    """Return the device probability function for one configuration."""
    if config.forward_path == "scaled":
        if config.int8 is None:
            raise ValueError(f"{config.name} uses the scaled path and has no INT8 weights")
        return predict_device_int8_scaled(config.int8, device=device, dtype=dtype)
    return predict_device_float(config.params, device=device, dtype=dtype)


def build_resident_forward(
    config: Configuration,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> tuple[nn.Module | None, Callable[[torch.Tensor], torch.Tensor]]:
    """Return a callable that maps a device-resident batch to probabilities.

    For the float and dequant paths this is a module forward plus softmax.
    For the scaled INT8 path it is a closure over int8 codes on the device.
    The first element is the module when one exists, else None, so callers can
    keep a reference alive for the timed loop.
    """
    if config.forward_path == "scaled":
        if config.int8 is None:
            raise ValueError(f"{config.name} uses the scaled path and has no INT8 weights")
        network = config.int8
        codes = [
            torch.from_numpy(np.ascontiguousarray(layer)).to(device=device, dtype=torch.int8)
            for layer in network.quantized
        ]
        scales = [
            torch.from_numpy(np.ascontiguousarray(scale, dtype=np.float64)).to(
                device=device, dtype=dtype
            )
            for scale in network.scales
        ]
        biases = [
            torch.from_numpy(np.ascontiguousarray(bias, dtype=np.float64)).to(
                device=device, dtype=dtype
            )
            for bias in network.biases
        ]
        activations = network.activations

        def forward_scaled(batch: torch.Tensor) -> torch.Tensor:
            current = batch
            for weight, scale, bias, activation in zip(
                codes, scales, biases, activations, strict=True
            ):
                product = current @ weight.to(dtype).T
                current = product * scale + bias
                if activation == "relu":
                    current = torch.relu(current)
            return torch.softmax(current, dim=1)

        return None, forward_scaled

    module = module_from_parameters(config.params, device=device, dtype=dtype)
    module.eval()

    def forward_module(batch: torch.Tensor, _module=module) -> torch.Tensor:
        return torch.softmax(_module(batch), dim=1)

    return module, forward_module
