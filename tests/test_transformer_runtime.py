"""Transformer PyTorch runtime: logits, factors, heads, scaled INT8, accuracy gate."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nef.transformer.convert import (
    TransformerConfiguration,
    low_rank_ffn,
    prune_ffn,
    prune_heads,
    prune_heads_and_ffn,
)
from nef.transformer.int8 import predict_scaled, quantize_transformer
from nef.transformer.model import forward, initialize_transformer, predict
from nef.transformer.runtime import (
    ACCURACY_MATCH,
    AccuracyMismatch,
    measure_dual,
    numpy_predict,
    require_combination_grid,
)
from nef.transformer.torch_forward import (
    logits_torch,
    predict_configuration_torch,
    predict_torch_int8_scaled,
)


def test_torch_logits_match_numpy_on_a_tiny_transformer():
    params = initialize_transformer(seed=0)
    images = np.random.default_rng(1).random((3, 784))
    assert logits_torch(params, images) == pytest.approx(forward(images, params).logits, abs=1e-12)


def test_combined_head_and_ffn_logits_match_numpy():
    params = prune_heads_and_ffn(initialize_transformer(seed=6), n_drop=1, fraction=0.3)
    expected_ffn = prune_ffn(initialize_transformer(seed=6), 0.3).blocks[0].ffn.weights[0].shape[0]
    assert params.blocks[0].w_qkv.shape[0] == 144
    assert params.blocks[0].ffn.weights[0].shape[0] == expected_ffn
    images = np.random.default_rng(7).random((2, 784))
    assert logits_torch(params, images) == pytest.approx(forward(images, params).logits, abs=1e-12)


def test_head_pruned_logits_match_numpy():
    params = prune_heads(initialize_transformer(seed=1), n_drop=1)
    images = np.random.default_rng(2).random((2, 28, 28))
    assert logits_torch(params, images) == pytest.approx(forward(images, params).logits, abs=1e-12)


def test_explicit_ffn_factors_match_numpy_and_keep_gelu_after_the_expand_pair():
    params = low_rank_ffn(initialize_transformer(seed=2), fraction=0.5)
    assert params.blocks[0].ffn.activations == ("identity", "gelu", "identity", "identity")
    images = np.random.default_rng(3).random((2, 784))
    assert logits_torch(params, images) == pytest.approx(forward(images, params).logits, abs=1e-12)


def test_scaled_int8_matches_numpy_on_a_small_batch():
    params = initialize_transformer(seed=3)
    network = quantize_transformer(params)
    images = np.random.default_rng(4).random((4, 784))
    numpy_probabilities = predict_scaled(images, network)
    torch_probabilities = predict_torch_int8_scaled(network)(images)
    assert torch_probabilities == pytest.approx(numpy_probabilities, abs=1e-12)


def test_measure_dual_rejects_an_accuracy_gap(monkeypatch):
    params = initialize_transformer(seed=4)
    config = TransformerConfiguration("tiny", params)
    images = np.random.default_rng(5).random((8, 784))
    labels = np.zeros(8, dtype=np.int64)
    baseline = numpy_predict(config)
    numpy_fn = numpy_predict(config)

    def fake_loss_and_accuracy(predict_fn, images, labels):
        if predict_fn is numpy_fn:
            return 0.1, 0.5
        return 0.1, 0.9

    from nef.transformer import runtime as runtime_module

    monkeypatch.setattr(runtime_module, "numpy_predict", lambda _config: numpy_fn)
    monkeypatch.setattr(runtime_module, "predict_configuration_torch", lambda _config: object())
    monkeypatch.setattr(runtime_module, "loss_and_accuracy_of", fake_loss_and_accuracy)
    with pytest.raises(AccuracyMismatch, match="tiny"):
        measure_dual(config, images, labels, baseline, batch_size=4, warmup=0, repeats=1)


def test_combination_grid_check_rejects_a_missing_row():
    params = initialize_transformer(seed=8)
    with pytest.raises(SystemExit, match="missing"):
        require_combination_grid(params, [TransformerConfiguration("baseline", params)])


def test_accuracy_match_constant_is_the_specification_value():
    assert ACCURACY_MATCH == 1e-12


def test_a_dual_measurement_on_a_tiny_net_agrees():
    params = initialize_transformer(seed=5)
    config = TransformerConfiguration("tiny", params)
    rng = np.random.default_rng(6)
    images = rng.random((8, 784))
    labels = rng.integers(0, 10, size=8)
    row = measure_dual(
        config,
        images,
        labels,
        numpy_predict(config),
        batch_size=4,
        warmup=1,
        repeats=2,
    )
    assert row.numpy.accuracy == row.torch.accuracy
    assert row.numpy.throughput_per_s > 0
    assert row.torch.throughput_per_s > 0
    probabilities = predict_configuration_torch(config)(images)
    assert probabilities == pytest.approx(predict(images, params), abs=1e-12)
