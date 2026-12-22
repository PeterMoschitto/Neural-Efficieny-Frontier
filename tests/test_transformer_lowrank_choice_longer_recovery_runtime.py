"""Longer post-factor recovery dual-kernel gates."""

import pytest

torch = pytest.importorskip("torch")

from nef.bench.protocol import Measurement
from nef.transformer.lowrank_choice import CHOICE_NAME
from nef.transformer.lowrank_choice_longer_recovery import (
    FIRST_RECOVERY_STEPS,
    LONGER_STEPS,
    LOWRANK_025_LONGER_NAME,
    LOWRANK_05_LONGER_NAME,
    REFERENCE_STEPS,
    ROW_NAMES,
)
from nef.transformer.lowrank_choice_longer_recovery_runtime import (
    PUBLISHED_ACCURACY,
    require_published_accuracies,
)
from nef.transformer.runtime import DualMeasurement


def _row(name: str, accuracy: float) -> DualMeasurement:
    measurement = Measurement(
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
    return DualMeasurement(
        name=name,
        parameters=1,
        stored_bytes=1,
        flops=1,
        numpy=measurement,
        torch=measurement,
    )


def test_published_accuracy_table_matches_the_longer_recovery_rows():
    assert FIRST_RECOVERY_STEPS == 400
    assert REFERENCE_STEPS == 400
    assert LONGER_STEPS == 800
    assert tuple(PUBLISHED_ACCURACY) == ROW_NAMES
    assert PUBLISHED_ACCURACY[CHOICE_NAME] == 0.8688
    assert PUBLISHED_ACCURACY[LOWRANK_05_LONGER_NAME] == 0.8743
    assert PUBLISHED_ACCURACY[LOWRANK_025_LONGER_NAME] == 0.8683


def test_published_accuracy_gate_rejects_a_drifted_row():
    rows = [_row(name, PUBLISHED_ACCURACY[name]) for name in ROW_NAMES]
    require_published_accuracies(rows)
    rows[-1] = _row(ROW_NAMES[-1], 0.8500)
    with pytest.raises(SystemExit, match="0.8683"):
        require_published_accuracies(rows)
