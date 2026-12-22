"""Post-factor recovery dual-kernel gates."""

import pytest

torch = pytest.importorskip("torch")

from nef.bench.protocol import Measurement
from nef.transformer.lowrank_choice import CHOICE_NAME
from nef.transformer.lowrank_choice_recovery import (
    LOWRANK_025_NAME,
    LOWRANK_025_RECOVER_NAME,
    LOWRANK_05_NAME,
    LOWRANK_05_RECOVER_NAME,
    RECOVERY_STEPS,
    ROW_NAMES,
)
from nef.transformer.lowrank_choice_recovery_runtime import (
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


def test_published_accuracy_table_matches_the_recovery_rows():
    assert RECOVERY_STEPS == 400
    assert tuple(PUBLISHED_ACCURACY) == ROW_NAMES
    assert PUBLISHED_ACCURACY[CHOICE_NAME] == 0.8688
    assert PUBLISHED_ACCURACY[LOWRANK_05_NAME] == 0.8614
    assert PUBLISHED_ACCURACY[LOWRANK_05_RECOVER_NAME] == 0.8630
    assert PUBLISHED_ACCURACY[LOWRANK_025_NAME] == 0.8137
    assert PUBLISHED_ACCURACY[LOWRANK_025_RECOVER_NAME] == 0.8639


def test_published_accuracy_gate_rejects_a_drifted_row():
    rows = [_row(name, PUBLISHED_ACCURACY[name]) for name in ROW_NAMES]
    require_published_accuracies(rows)
    rows[-1] = _row(ROW_NAMES[-1], 0.8500)
    with pytest.raises(SystemExit, match="0.8639"):
        require_published_accuracies(rows)
