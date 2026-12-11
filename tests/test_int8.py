"""Weight-only INT8: the scale, the stored codes, and both matmul paths."""

import numpy as np
import pytest

from nef.convert.int8 import (
    Int8Network,
    dequantize_network,
    forward_int8,
    quantize_matrix,
    quantize_network,
    stored_bytes,
)
from nef.nn.mlp import MLPParameters, parameter_bytes


def test_each_code_is_within_half_a_scale_of_the_original_weight():
    weight = np.array([[1.0, -0.4, 0.2], [0.0, 0.0, 0.0], [0.3, -0.3, 0.05]])
    codes, scale = quantize_matrix(weight)
    rebuilt = codes.astype(np.float64) * scale[:, None]
    assert codes.dtype == np.int8
    assert np.all(np.abs(codes) <= 127)
    assert rebuilt[1].tolist() == [0.0, 0.0, 0.0]
    assert scale[1] == pytest.approx(1.0)
    error = np.abs(rebuilt - weight)
    assert np.all(error <= (0.5 * scale[:, None]) + 1e-8)


def test_scaled_integer_activation_matches_a_hand_product():
    # q = [[3, -1]], scale 0.5, bias 0.25.
    # Integer activation [1, 2] gives 1*3 + 2*(-1) = 1, then 1*0.5 + 0.25 = 0.75.
    network = Int8Network(
        (np.array([[3, -1]], dtype=np.int8),),
        (np.array([0.5]),),
        (np.array([0.25]),),
        ("identity",),
    )
    logits = forward_int8(np.array([[1, 2]], dtype=np.int32), network, path="scaled").logits
    assert logits == pytest.approx(np.array([[0.75]]))


def test_dequant_and_scaled_float_paths_agree():
    rng = np.random.default_rng(0)
    params = MLPParameters(
        (rng.normal(size=(4, 5)), rng.normal(size=(3, 4))),
        (np.zeros(4), np.zeros(3)),
    )
    network = quantize_network(params)
    inputs = rng.normal(size=(6, 5))
    dequant = forward_int8(inputs, network, path="dequant").logits
    scaled = forward_int8(inputs, network, path="scaled").logits
    assert scaled == pytest.approx(dequant, abs=1e-8)


def test_int8_storage_is_smaller_than_float64_weights():
    rng = np.random.default_rng(1)
    params = MLPParameters((rng.normal(size=(32, 64)),), (np.zeros(32),))
    network = quantize_network(params)
    assert stored_bytes(network) < parameter_bytes(params)
    rebuilt = dequantize_network(network)
    assert rebuilt.weights[0].shape == params.weights[0].shape
    assert np.max(np.abs(rebuilt.weights[0] - params.weights[0])) <= 0.5 * network.scales[0].max() + 1e-8
