"""Scaled INT8 path for the patch transformer."""

from __future__ import annotations

import numpy as np
import pytest

from nef.convert.int8 import quantize_matrix
from nef.transformer.int8 import (
    dequantize_transformer,
    predict_scaled,
    quantize_transformer,
    scaled_linear,
    stored_bytes_int8,
)
from nef.transformer.model import initialize_transformer, parameter_bytes, predict


def test_scaled_linear_matches_dequant_on_hand_matrix():
    weight = np.array([[0.5, -1.0, 0.25], [1.0, 0.0, -0.5]], dtype=np.float64)
    bias = np.array([0.1, -0.2], dtype=np.float64)
    codes, scales = quantize_matrix(weight)
    from nef.transformer.int8 import QuantizedLinear

    layer = QuantizedLinear(codes, scales, bias)
    x = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 0.0]], dtype=np.float64)
    dequant = x @ layer.dequant_weight().T + bias
    scaled = scaled_linear(x, layer)
    assert scaled == pytest.approx(dequant, abs=1e-12)


def test_scaled_and_dequant_agree_on_tiny_transformer():
    params = initialize_transformer(seed=0)
    network = quantize_transformer(params)
    dequant = dequantize_transformer(network)
    images = np.random.default_rng(7).random((4, 784))
    left = predict_scaled(images, network)
    right = predict(images, dequant)
    assert left == pytest.approx(right, abs=1e-9)


def test_stored_bytes_count_int8_codes_not_float_weights():
    params = initialize_transformer(seed=1)
    network = quantize_transformer(params)
    float_bytes = parameter_bytes(params)
    int8_bytes = stored_bytes_int8(network)
    assert int8_bytes < float_bytes
    # Patch embed alone: codes + scales + bias vs float weight + bias.
    patch_float = params.patch_w.nbytes + params.patch_b.nbytes
    patch_int8 = network.patch.stored_bytes()
    assert patch_int8 < patch_float
    assert network.patch.codes.dtype == np.int8
