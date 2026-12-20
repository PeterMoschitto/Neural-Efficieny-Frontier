"""Combination longer recovery keeps the pinned budgets, shapes, and gates."""

from __future__ import annotations

import numpy as np
import pytest

from nef.bench.protocol import Measurement
from nef.transformer.combination_longer_recovery import (
    BLOCK0_NAME,
    EXPECTED_BYTES,
    EXPECTED_FLOPS,
    LONGER_RECOVERY_STEPS,
    MIXED_NAME,
    REFERENCE_RECOVERY_STEPS,
    ROW_NAMES,
    build_combination_longer_recovery_configurations,
    require_published_accuracies,
)
from nef.transformer.model import (
    block_n_heads,
    dominant_flops,
    initialize_transformer,
    parameter_bytes,
    predict,
)


def test_recovery_budgets_are_the_pinned_counts():
    assert REFERENCE_RECOVERY_STEPS == 400
    assert LONGER_RECOVERY_STEPS == 800


def test_combination_longer_recovery_rows_keep_shapes():
    params = initialize_transformer(seed=0)
    rng = np.random.default_rng(1)
    images = rng.random((16, 784))
    labels = rng.integers(0, 10, size=16)
    configs = build_combination_longer_recovery_configurations(params, images, labels)
    assert [config.name for config in configs] == list(ROW_NAMES)
    by_name = {config.name: config for config in configs}

    block0 = by_name[f"{BLOCK0_NAME} + recover 800"]
    assert block_n_heads(block0.params.blocks[0]) == 3
    assert block_n_heads(block0.params.blocks[1]) == 4
    assert block0.params.blocks[0].w_qkv.shape == (144, 64)
    assert block0.params.blocks[1].w_qkv.shape == (192, 64)
    assert block0.params.blocks[0].ffn.weights[0].shape[0] == 90
    assert block0.params.blocks[1].ffn.weights[0].shape[0] == 128
    assert dominant_flops(block0.params) == EXPECTED_FLOPS
    assert parameter_bytes(block0.params) == EXPECTED_BYTES
    assert predict(images[:2], block0.params).shape == (2, 10)

    mixed = by_name[f"{MIXED_NAME} + recover 800"]
    assert block_n_heads(mixed.params.blocks[0]) == 4
    assert block_n_heads(mixed.params.blocks[1]) == 3
    assert mixed.params.blocks[0].w_qkv.shape == (192, 64)
    assert mixed.params.blocks[1].w_qkv.shape == (144, 64)
    assert mixed.params.blocks[0].ffn.weights[0].shape[0] == 90
    assert mixed.params.blocks[1].ffn.weights[0].shape[0] == 128
    assert dominant_flops(mixed.params) == EXPECTED_FLOPS
    assert parameter_bytes(mixed.params) == EXPECTED_BYTES
    assert predict(images[:2], mixed.params).shape == (2, 10)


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
            repeats=1,
            blas_threads="test",
        )

    rows = [
        row("baseline", 0.8744),
        row("ffn prune 30% + recover", 0.8688),
        row(f"{BLOCK0_NAME} + recover", 0.8648),
        row(f"{BLOCK0_NAME} + recover 800", 0.8660),
        row(f"{MIXED_NAME} + recover", 0.8500),
        row(f"{MIXED_NAME} + recover 800", 0.8660),
    ]
    with pytest.raises(SystemExit, match="0.8642"):
        require_published_accuracies(rows)
