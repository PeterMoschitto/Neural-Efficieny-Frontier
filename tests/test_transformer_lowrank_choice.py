"""Low-rank of the floor choice keeps the pinned budget, shapes, and gates."""

from __future__ import annotations

import numpy as np
import pytest

from nef.bench.protocol import Measurement
from nef.transformer.convert import prune_ffn
from nef.transformer.lowrank_choice import (
    CHOICE_NAME,
    EXPECTED_CHOICE_BYTES,
    EXPECTED_CHOICE_FLOPS,
    EXPECTED_FFN_WIDTH,
    EXPECTED_LOWRANK_025_BYTES,
    EXPECTED_LOWRANK_025_FLOPS,
    EXPECTED_LOWRANK_025_RANK,
    EXPECTED_LOWRANK_05_BYTES,
    EXPECTED_LOWRANK_05_FLOPS,
    EXPECTED_LOWRANK_05_RANK,
    LOWRANK_025_NAME,
    LOWRANK_05_NAME,
    PUBLISHED_CHOICE_ACCURACY,
    RECOVERY_STEPS,
    ROW_NAMES,
    build_lowrank_choice_configurations,
    require_published_accuracies,
)
from nef.transformer.model import (
    dominant_flops,
    initialize_transformer,
    parameter_bytes,
    predict,
)


def test_recovery_budget_is_the_pinned_count():
    assert RECOVERY_STEPS == 400


def test_lowrank_choice_rows_keep_shapes():
    params = initialize_transformer(seed=0)
    rng = np.random.default_rng(1)
    images = rng.random((16, 784))
    labels = rng.integers(0, 10, size=16)
    configs = build_lowrank_choice_configurations(params, images, labels)
    assert [config.name for config in configs] == list(ROW_NAMES)
    by_name = {config.name: config for config in configs}

    choice = by_name[CHOICE_NAME]
    assert all(
        block.ffn.weights[0].shape[0] == EXPECTED_FFN_WIDTH for block in choice.params.blocks
    )
    assert dominant_flops(choice.params) == EXPECTED_CHOICE_FLOPS
    assert parameter_bytes(choice.params) == EXPECTED_CHOICE_BYTES
    assert predict(images[:2], choice.params).shape == (2, 10)

    lowrank_05 = by_name[LOWRANK_05_NAME]
    assert all(len(block.ffn.weights) == 4 for block in lowrank_05.params.blocks)
    assert all(
        block.ffn.weights[0].shape[0] == EXPECTED_LOWRANK_05_RANK
        for block in lowrank_05.params.blocks
    )
    assert dominant_flops(lowrank_05.params) == EXPECTED_LOWRANK_05_FLOPS
    assert parameter_bytes(lowrank_05.params) == EXPECTED_LOWRANK_05_BYTES
    assert predict(images[:2], lowrank_05.params).shape == (2, 10)

    lowrank_025 = by_name[LOWRANK_025_NAME]
    assert all(
        block.ffn.weights[0].shape[0] == EXPECTED_LOWRANK_025_RANK
        for block in lowrank_025.params.blocks
    )
    assert dominant_flops(lowrank_025.params) == EXPECTED_LOWRANK_025_FLOPS
    assert parameter_bytes(lowrank_025.params) == EXPECTED_LOWRANK_025_BYTES
    assert predict(images[:2], lowrank_025.params).shape == (2, 10)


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
        row(CHOICE_NAME, PUBLISHED_CHOICE_ACCURACY),
        row(LOWRANK_05_NAME, 0.8680),
        row(LOWRANK_025_NAME, 0.8600),
    ]
    require_published_accuracies(good)
    bad = [
        row("baseline", 0.8744),
        row(CHOICE_NAME, 0.8600),
        row(LOWRANK_05_NAME, 0.8680),
        row(LOWRANK_025_NAME, 0.8600),
    ]
    with pytest.raises(SystemExit, match="0.8688"):
        require_published_accuracies(bad)


def test_prune_30_width_matches_expected_constant():
    params = prune_ffn(initialize_transformer(seed=2), 0.3)
    assert params.blocks[0].ffn.weights[0].shape[0] == EXPECTED_FFN_WIDTH
    assert dominant_flops(params) == EXPECTED_CHOICE_FLOPS
    assert parameter_bytes(params) == EXPECTED_CHOICE_BYTES
