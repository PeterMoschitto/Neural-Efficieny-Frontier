"""INT8 recovered-combination dual-kernel gates."""

import pytest

torch = pytest.importorskip("torch")

from nef.bench.protocol import Measurement
from nef.transformer.int8_recovered_combinations import (
    CHOICE_NAME,
    LONGER_STEPS,
    REFERENCE_STEPS,
    ROW_NAMES,
)
from nef.transformer.int8_recovered_combinations_runtime import (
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


def test_published_accuracy_table_matches_the_int8_recovered_rows():
    assert REFERENCE_STEPS == 400
    assert LONGER_STEPS == 800
    assert tuple(PUBLISHED_ACCURACY) == ROW_NAMES
    assert PUBLISHED_ACCURACY[CHOICE_NAME] == 0.8688
    assert PUBLISHED_ACCURACY["int8 of head prune 1 + ffn prune 30% + recover 800"] == 0.8685
    assert (
        PUBLISHED_ACCURACY[
            "int8 scaled of block 1 head prune 1 + block 0 ffn prune 30% + recover 800"
        ]
        == 0.8742
    )


def test_published_accuracy_gate_rejects_a_drifted_row():
    rows = [_row(name, PUBLISHED_ACCURACY[name]) for name in ROW_NAMES]
    require_published_accuracies(rows)
    rows[3] = _row(ROW_NAMES[3], 0.8600)
    with pytest.raises(SystemExit, match="0.8685"):
        require_published_accuracies(rows)
