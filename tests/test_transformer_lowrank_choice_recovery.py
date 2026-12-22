"""Post-factor recovery of the floor choice keeps the pinned budget, shapes, and gates."""

from __future__ import annotations

import numpy as np
import pytest

from nef.bench.protocol import Measurement
from nef.transformer.lowrank_choice import (
    CHOICE_NAME,
    EXPECTED_LOWRANK_025_BYTES,
    EXPECTED_LOWRANK_025_FLOPS,
    EXPECTED_LOWRANK_025_RANK,
    EXPECTED_LOWRANK_05_BYTES,
    EXPECTED_LOWRANK_05_FLOPS,
    EXPECTED_LOWRANK_05_RANK,
    LOWRANK_025_NAME,
    LOWRANK_05_NAME,
    PUBLISHED_CHOICE_ACCURACY,
)
from nef.transformer.lowrank_choice_recovery import (
    LOWRANK_025_RECOVER_NAME,
    LOWRANK_05_RECOVER_NAME,
    PUBLISHED_ACCURACY,
    PUBLISHED_LOWRANK_025_ACCURACY,
    PUBLISHED_LOWRANK_05_ACCURACY,
    RECOVERY_STEPS,
    ROW_NAMES,
    build_lowrank_choice_recovery_configurations,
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


def test_lowrank_choice_recovery_rows_keep_shapes():
    params = initialize_transformer(seed=0)
    rng = np.random.default_rng(1)
    images = rng.random((16, 784))
    labels = rng.integers(0, 10, size=16)
    configs = build_lowrank_choice_recovery_configurations(params, images, labels)
    assert [config.name for config in configs] == list(ROW_NAMES)
    by_name = {config.name: config for config in configs}

    for name, rank, flops, bytes_count in (
        (LOWRANK_05_NAME, EXPECTED_LOWRANK_05_RANK, EXPECTED_LOWRANK_05_FLOPS, EXPECTED_LOWRANK_05_BYTES),
        (
            LOWRANK_05_RECOVER_NAME,
            EXPECTED_LOWRANK_05_RANK,
            EXPECTED_LOWRANK_05_FLOPS,
            EXPECTED_LOWRANK_05_BYTES,
        ),
        (
            LOWRANK_025_NAME,
            EXPECTED_LOWRANK_025_RANK,
            EXPECTED_LOWRANK_025_FLOPS,
            EXPECTED_LOWRANK_025_BYTES,
        ),
        (
            LOWRANK_025_RECOVER_NAME,
            EXPECTED_LOWRANK_025_RANK,
            EXPECTED_LOWRANK_025_FLOPS,
            EXPECTED_LOWRANK_025_BYTES,
        ),
    ):
        config = by_name[name]
        assert all(len(block.ffn.weights) == 4 for block in config.params.blocks)
        assert all(
            block.ffn.weights[0].shape[0] == rank for block in config.params.blocks
        )
        assert dominant_flops(config.params) == flops
        assert parameter_bytes(config.params) == bytes_count
        assert predict(images[:2], config.params).shape == (2, 10)

    recovered_05 = by_name[LOWRANK_05_RECOVER_NAME]
    unrecovered_05 = by_name[LOWRANK_05_NAME]
    assert not np.array_equal(
        recovered_05.params.blocks[0].ffn.weights[0],
        unrecovered_05.params.blocks[0].ffn.weights[0],
    )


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
        row(LOWRANK_05_NAME, PUBLISHED_LOWRANK_05_ACCURACY),
        row(LOWRANK_05_RECOVER_NAME, 0.8680),
        row(LOWRANK_025_NAME, PUBLISHED_LOWRANK_025_ACCURACY),
        row(LOWRANK_025_RECOVER_NAME, 0.8400),
    ]
    require_published_accuracies(good)
    bad = list(good)
    bad[1] = row(CHOICE_NAME, 0.8600)
    with pytest.raises(SystemExit, match="0.8688"):
        require_published_accuracies(bad)
    drifted_lowrank = list(good)
    drifted_lowrank[2] = row(LOWRANK_05_NAME, 0.8500)
    with pytest.raises(SystemExit, match="0.8614"):
        require_published_accuracies(drifted_lowrank)


def test_published_accuracy_table_covers_the_gated_rows():
    assert tuple(PUBLISHED_ACCURACY) == (CHOICE_NAME, LOWRANK_05_NAME, LOWRANK_025_NAME)
    assert PUBLISHED_ACCURACY[CHOICE_NAME] == 0.8688
    assert PUBLISHED_ACCURACY[LOWRANK_05_NAME] == 0.8614
    assert PUBLISHED_ACCURACY[LOWRANK_025_NAME] == 0.8137
