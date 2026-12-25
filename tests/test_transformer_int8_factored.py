"""INT8 of recovered factored rows keeps four maps, shapes, and the accuracy gate."""

from __future__ import annotations

import numpy as np
import pytest

from nef.bench.protocol import Measurement
from nef.transformer.convert import int8_dequant, low_rank_ffn, prune_ffn
from nef.transformer.int8 import (
    dequantize_transformer,
    predict_scaled,
    quantize_transformer,
    stored_bytes_int8,
)
from nef.transformer.int8_factored import (
    CHOICE_NAME,
    FACTORED,
    LONGER_STEPS,
    PUBLISHED_ACCURACIES,
    REFERENCE_STEPS,
    ROW_NAMES,
    build_int8_factored_configurations,
    require_published_accuracies,
)
from nef.transformer.model import (
    dominant_flops,
    initialize_transformer,
    parameter_bytes,
    predict,
)


def test_factored_scaled_int8_matches_dequant_and_keeps_four_maps():
    params = low_rank_ffn(initialize_transformer(seed=0), 0.5)
    assert all(len(block.ffn.weights) == 4 for block in params.blocks)
    network = quantize_transformer(params)
    assert all(len(block.ffn_maps) == 4 for block in network.blocks)
    dequant = dequantize_transformer(network)
    assert all(len(block.ffn.weights) == 4 for block in dequant.blocks)
    images = np.random.default_rng(7).random((4, 784))
    left = predict_scaled(images, network)
    right = predict(images, dequant)
    assert left == pytest.approx(right, abs=1e-9)
    assert stored_bytes_int8(network) < parameter_bytes(params)
    reconstructed = int8_dequant(params)
    assert all(len(block.ffn.weights) == 4 for block in reconstructed.blocks)
    assert dominant_flops(reconstructed) == dominant_flops(params)


def test_dense_scaled_int8_still_matches_dequant():
    params = initialize_transformer(seed=1)
    network = quantize_transformer(params)
    assert all(len(block.ffn_maps) == 2 for block in network.blocks)
    images = np.random.default_rng(3).random((3, 784))
    left = predict_scaled(images, network)
    right = predict(images, dequantize_transformer(network))
    assert left == pytest.approx(right, abs=1e-9)


def test_row_names_follow_the_pinned_order():
    assert REFERENCE_STEPS == 400
    assert LONGER_STEPS == 800
    assert len(ROW_NAMES) == 14
    assert ROW_NAMES[0] == "baseline"
    assert ROW_NAMES[1] == CHOICE_NAME
    assert ROW_NAMES[2] == "ffn low-rank 0.5 + recover"
    assert ROW_NAMES[-1] == (
        "int8 scaled of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800"
    )
    assert {name for name, *_rest in FACTORED} == {
        "ffn low-rank 0.5 + recover",
        "ffn prune 20% + low-rank 0.5 + recover",
        "ffn low-rank 0.5 of ffn prune 30% + recover + recover 800",
        "ffn low-rank 0.25 of ffn prune 30% + recover + recover 800",
    }


def test_int8_factored_rows_keep_shapes():
    params = initialize_transformer(seed=0)
    rng = np.random.default_rng(1)
    images = rng.random((16, 784))
    labels = rng.integers(0, 10, size=16)
    configs = build_int8_factored_configurations(params, images, labels)
    assert [config.name for config in configs] == list(ROW_NAMES)
    by_name = {config.name: config for config in configs}

    half = by_name["ffn low-rank 0.5 + recover"]
    assert all(block.ffn.expand_out == 128 for block in half.params.blocks)
    assert all(block.ffn.weights[0].shape[0] == 32 for block in half.params.blocks)
    assert dominant_flops(half.params) == 2199296
    assert parameter_bytes(half.params) == 512080

    pruned = by_name["ffn prune 20% + low-rank 0.5 + recover"]
    assert all(block.ffn.expand_out == 103 for block in pruned.params.blocks)
    assert dominant_flops(pruned.params) == 2090496
    assert parameter_bytes(pruned.params) == 486080

    quarter = by_name["ffn low-rank 0.25 of ffn prune 30% + recover + recover 800"]
    assert all(block.ffn.expand_out == 90 for block in quarter.params.blocks)
    assert all(block.ffn.weights[0].shape[0] == 16 for block in quarter.params.blocks)
    assert dominant_flops(quarter.params) == 1698816
    assert parameter_bytes(quarter.params) == 393200

    dequant = by_name["int8 of ffn low-rank 0.5 + recover"]
    assert dequant.forward_path == "int8_dequant"
    assert all(len(block.ffn.weights) == 4 for block in dequant.params.blocks)
    assert dominant_flops(dequant.params) == 2199296
    assert parameter_bytes(dequant.params) == 512080

    scaled = by_name["int8 scaled of ffn low-rank 0.5 + recover"]
    assert scaled.forward_path == "int8_scaled"
    assert scaled.int8 is not None
    assert all(len(block.ffn_maps) == 4 for block in scaled.int8.blocks)
    assert stored_bytes_int8(scaled.int8) < 512080
    assert scaled.int8.blocks[0].ffn_maps[0].codes.dtype == np.int8
    assert predict(images[:2], half.params).shape == (2, 10)


def test_published_accuracy_gate_rejects_a_drifted_row():
    def row(name: str, accuracy: float) -> Measurement:
        return Measurement(
            name=name,
            accuracy=accuracy,
            agreement=1.0,
            loss=0.1,
            parameters=1,
            stored_bytes=1,
            flops=1,
            activation_bytes=0,
            latency_p50_s=0.01,
            latency_p95_s=0.01,
            throughput_per_s=100.0,
            batch_size=64,
            repeats=100,
            blas_threads="1",
        )

    good = [
        row("baseline", 0.8744),
        *[row(name, accuracy) for name, accuracy in PUBLISHED_ACCURACIES.items()],
    ]
    require_published_accuracies(good)
    bad = [
        row("baseline", 0.8744),
        *[
            row(
                name,
                0.8600 if name == "ffn low-rank 0.5 + recover" else accuracy,
            )
            for name, accuracy in PUBLISHED_ACCURACIES.items()
        ],
    ]
    with pytest.raises(SystemExit, match="0.8667"):
        require_published_accuracies(bad)


def test_prune_then_factor_keeps_the_pinned_width():
    params = low_rank_ffn(prune_ffn(initialize_transformer(seed=2), 0.2), 0.5)
    assert params.blocks[0].ffn.expand_out == 103
    assert dominant_flops(params) == 2090496
    assert parameter_bytes(params) == 486080
