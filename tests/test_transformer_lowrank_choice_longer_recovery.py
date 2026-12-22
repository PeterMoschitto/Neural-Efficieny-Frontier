"""Longer post-factor recovery keeps the pinned budgets, shapes, and gates."""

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
from nef.transformer.lowrank_choice_longer_recovery import (
    LONGER_STEPS,
    LOWRANK_025_LONGER_NAME,
    LOWRANK_05_LONGER_NAME,
    PUBLISHED_ACCURACY,
    PUBLISHED_LOWRANK_025_ACCURACY,
    PUBLISHED_LOWRANK_025_RECOVER_ACCURACY,
    PUBLISHED_LOWRANK_05_ACCURACY,
    PUBLISHED_LOWRANK_05_RECOVER_ACCURACY,
    REFERENCE_STEPS,
    ROW_NAMES,
    build_lowrank_choice_longer_recovery_configurations,
    require_published_accuracies,
)
from nef.transformer.lowrank_choice_recovery import (
    LOWRANK_025_RECOVER_NAME,
    LOWRANK_05_RECOVER_NAME,
)
from nef.transformer.model import (
    dominant_flops,
    initialize_transformer,
    parameter_bytes,
    predict,
)


def test_recovery_budgets_are_the_pinned_counts():
    assert REFERENCE_STEPS == 400
    assert LONGER_STEPS == 800


def test_lowrank_choice_longer_recovery_rows_keep_shapes():
    params = initialize_transformer(seed=0)
    rng = np.random.default_rng(1)
    images = rng.random((16, 784))
    labels = rng.integers(0, 10, size=16)
    configs = build_lowrank_choice_longer_recovery_configurations(params, images, labels)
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
            LOWRANK_05_LONGER_NAME,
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
        (
            LOWRANK_025_LONGER_NAME,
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

    longer_05 = by_name[LOWRANK_05_LONGER_NAME]
    short_05 = by_name[LOWRANK_05_RECOVER_NAME]
    assert not np.array_equal(
        longer_05.params.blocks[0].ffn.weights[0],
        short_05.params.blocks[0].ffn.weights[0],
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
        row(LOWRANK_05_RECOVER_NAME, PUBLISHED_LOWRANK_05_RECOVER_ACCURACY),
        row(LOWRANK_05_LONGER_NAME, 0.8700),
        row(LOWRANK_025_NAME, PUBLISHED_LOWRANK_025_ACCURACY),
        row(LOWRANK_025_RECOVER_NAME, PUBLISHED_LOWRANK_025_RECOVER_ACCURACY),
        row(LOWRANK_025_LONGER_NAME, 0.8700),
    ]
    require_published_accuracies(good)
    bad = list(good)
    bad[3] = row(LOWRANK_05_RECOVER_NAME, 0.8500)
    with pytest.raises(SystemExit, match="0.8630"):
        require_published_accuracies(bad)


def test_published_accuracy_table_covers_the_gated_rows():
    assert tuple(PUBLISHED_ACCURACY) == (
        CHOICE_NAME,
        LOWRANK_05_NAME,
        LOWRANK_05_RECOVER_NAME,
        LOWRANK_025_NAME,
        LOWRANK_025_RECOVER_NAME,
    )
    assert PUBLISHED_ACCURACY[CHOICE_NAME] == 0.8688
    assert PUBLISHED_ACCURACY[LOWRANK_05_RECOVER_NAME] == 0.8630
    assert PUBLISHED_ACCURACY[LOWRANK_025_RECOVER_NAME] == 0.8639
