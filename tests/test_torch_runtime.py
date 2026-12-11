"""PyTorch runtime path: activations, logits, scaled INT8, accuracy gate."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nef.bench.protocol import predict_configuration
from nef.convert.int8 import forward_int8, quantize_network
from nef.convert.grid import Configuration
from nef.convert.low_rank import low_rank
from nef.nn.mlp import MLPParameters, forward, initialize_parameters
from nef.runtime.compare import ACCURACY_MATCH, AccuracyMismatch, measure_dual
from nef.runtime.torch_forward import (
    logits_torch,
    module_from_parameters,
    predict_configuration_torch,
    predict_torch_int8_scaled,
)


def test_a_low_rank_module_keeps_identity_between_the_factors():
    params = MLPParameters(
        (np.array([[1.0, 2.0], [2.0, 4.0]]),),
        (np.array([0.5, -0.25]),),
    )
    factored = low_rank(params, fraction=0.5)
    module = module_from_parameters(factored)
    assert module.activations == ("identity", "identity")
    inputs = np.array([[1.0, -1.0], [0.5, 0.25]])
    assert logits_torch(factored, inputs) == pytest.approx(forward(inputs, factored).logits, abs=1e-12)


def test_torch_logits_match_numpy_on_a_tiny_mlp():
    params = initialize_parameters((4, 3, 2), seed=0)
    inputs = np.random.default_rng(1).normal(size=(5, 4))
    assert logits_torch(params, inputs) == pytest.approx(forward(inputs, params).logits, abs=1e-12)


def test_scaled_int8_matches_numpy_on_a_hand_example():
    params = MLPParameters(
        (np.array([[1.0, -0.5], [0.25, 0.75]]),),
        (np.array([0.1, -0.2]),),
    )
    network = quantize_network(params)
    inputs = np.array([[1.0, 2.0], [-1.0, 0.5]])
    numpy_probabilities = forward_int8(inputs, network, path="scaled").probabilities
    torch_probabilities = predict_torch_int8_scaled(network)(inputs)
    assert torch_probabilities == pytest.approx(numpy_probabilities, abs=1e-12)


def test_measure_dual_rejects_an_accuracy_gap(monkeypatch):
    params = initialize_parameters((3, 2), seed=0)
    config = Configuration("tiny", params)
    images = np.random.default_rng(0).random((8, 3))
    labels = np.zeros(8, dtype=np.int64)
    baseline = predict_configuration(config)
    numpy_predict = predict_configuration(config)

    def fake_loss_and_accuracy(predict, images, labels):
        if predict is numpy_predict:
            return 0.1, 0.5
        return 0.1, 0.9

    from nef.runtime import compare as compare_module

    monkeypatch.setattr(compare_module, "predict_configuration", lambda _config: numpy_predict)
    monkeypatch.setattr(compare_module, "predict_configuration_torch", lambda _config: object())
    monkeypatch.setattr(compare_module, "loss_and_accuracy_of", fake_loss_and_accuracy)
    with pytest.raises(AccuracyMismatch, match="tiny"):
        measure_dual(config, images, labels, baseline, batch_size=4, warmup=0, repeats=1)


def test_accuracy_match_constant_is_the_specification_value():
    assert ACCURACY_MATCH == 1e-12


def test_a_dual_measurement_on_a_tiny_net_agrees():
    params = initialize_parameters((4, 3, 2), seed=2)
    config = Configuration("tiny", params)
    rng = np.random.default_rng(3)
    images = rng.random((16, 4))
    labels = rng.integers(0, 2, size=16)
    row = measure_dual(
        config,
        images,
        labels,
        predict_configuration(config),
        batch_size=4,
        warmup=1,
        repeats=3,
    )
    assert row.numpy.accuracy == row.torch.accuracy
    assert row.numpy.throughput_per_s > 0
    assert row.torch.throughput_per_s > 0
