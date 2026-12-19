"""Block-0 head recovery dual-kernel gates."""

import pytest

torch = pytest.importorskip("torch")

from nef.bench.protocol import Measurement
from nef.transformer.block0_head_recovery import (
    LONGER_RECOVERY_STEPS,
    REFERENCE_RECOVERY_STEPS,
    ROW_NAMES,
)
from nef.transformer.block0_head_recovery_runtime import (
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


def test_published_accuracy_table_matches_the_block0_recovery_rows():
    assert REFERENCE_RECOVERY_STEPS == 400
    assert LONGER_RECOVERY_STEPS == 800
    assert tuple(PUBLISHED_ACCURACY) == ROW_NAMES
    assert PUBLISHED_ACCURACY["block 0 head prune 1 + recover"] == 0.8644
    assert PUBLISHED_ACCURACY["block 0 head prune 1 + recover 800"] == 0.8716


def test_published_accuracy_gate_rejects_a_drifted_row():
    rows = [_row(name, PUBLISHED_ACCURACY[name]) for name in ROW_NAMES]
    rows[-1] = _row(ROW_NAMES[-1], 0.8600)
    with pytest.raises(SystemExit, match="recover 800"):
        require_published_accuracies(rows)
