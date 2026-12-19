"""Sensitivity dual-kernel gates."""

import pytest

torch = pytest.importorskip("torch")

from nef.bench.protocol import Measurement
from nef.transformer.runtime import DualMeasurement
from nef.transformer.sensitivity import ROW_NAMES
from nef.transformer.sensitivity_runtime import (
    PUBLISHED_ACCURACY,
    PUBLISHED_LABELS,
    labels_for,
    require_published_accuracies,
    require_published_labels,
)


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


def test_published_tables_match_the_sensitivity_rows():
    assert tuple(PUBLISHED_ACCURACY) == ROW_NAMES
    assert PUBLISHED_ACCURACY["block 1 ffn prune 30%"] == 0.8744
    assert PUBLISHED_LABELS["block 0 head prune 1"] == "low"
    assert PUBLISHED_LABELS["block 1 ffn prune 30%"] == "high"


def test_published_accuracy_gate_rejects_a_drifted_row():
    rows = [_row(name, PUBLISHED_ACCURACY[name]) for name in ROW_NAMES]
    rows[-1] = _row(ROW_NAMES[-1], 0.8600)
    with pytest.raises(SystemExit, match="block 1 head prune 1"):
        require_published_accuracies(rows)


def test_published_rows_reproduce_the_published_labels():
    rows = [_row(name, PUBLISHED_ACCURACY[name]) for name in ROW_NAMES]
    labels = labels_for(rows, 0.8657, "numpy")
    require_published_labels(labels)
    drifted = dict(labels)
    drifted["block 0 head prune 1"] = "medium"
    with pytest.raises(SystemExit, match="labels"):
        require_published_labels(drifted)
