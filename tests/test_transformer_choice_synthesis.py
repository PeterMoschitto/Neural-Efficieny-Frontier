"""Transformer choice synthesis gates."""

import pytest

torch = pytest.importorskip("torch")

from nef.bench.protocol import Measurement
from nef.transformer.choice_synthesis import (
    COMBINED_NAME,
    FACTORED_NAME,
    PUBLISHED_ACCURACY,
    ROW_NAMES,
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


def test_published_accuracy_table_matches_the_synthesis_rows():
    assert tuple(PUBLISHED_ACCURACY) == ROW_NAMES
    assert len(ROW_NAMES) == 7
    assert PUBLISHED_ACCURACY["ffn prune 30% + recover"] == 0.8688
    assert PUBLISHED_ACCURACY["int8 of ffn prune 30% + recover"] == 0.8691
    assert PUBLISHED_ACCURACY[COMBINED_NAME] == 0.8678
    assert PUBLISHED_ACCURACY[f"int8 of {COMBINED_NAME}"] == 0.8685
    assert PUBLISHED_ACCURACY[FACTORED_NAME] == 0.8683
    assert PUBLISHED_ACCURACY[f"int8 of {FACTORED_NAME}"] == 0.8678


def test_published_accuracy_gate_rejects_a_drifted_row():
    rows = [_row(name, PUBLISHED_ACCURACY[name]) for name in ROW_NAMES]
    require_published_accuracies(rows)
    rows[4] = _row(ROW_NAMES[4], 0.8600)
    with pytest.raises(SystemExit, match="0.8685"):
        require_published_accuracies(rows)
