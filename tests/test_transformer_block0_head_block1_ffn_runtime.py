"""Mixed-site dual-kernel gates."""

import pytest

torch = pytest.importorskip("torch")

from nef.bench.protocol import Measurement
from nef.transformer.block0_head_block1_ffn import COMBINED_NAME, ROW_NAMES
from nef.transformer.block0_head_block1_ffn_runtime import (
    PUBLISHED_ACCURACY,
    require_published_accuracies,
)
from nef.transformer.convert import RECOVERY_STEPS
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


def test_published_accuracy_table_matches_the_mixed_site_rows():
    assert RECOVERY_STEPS == 400
    assert tuple(PUBLISHED_ACCURACY) == ROW_NAMES
    assert PUBLISHED_ACCURACY[COMBINED_NAME] == 0.8277
    assert PUBLISHED_ACCURACY[f"{COMBINED_NAME} + recover"] == 0.8663


def test_published_accuracy_gate_rejects_a_drifted_row():
    rows = [_row(name, PUBLISHED_ACCURACY[name]) for name in ROW_NAMES]
    rows[-1] = _row(ROW_NAMES[-1], 0.8600)
    with pytest.raises(SystemExit, match="block 1 ffn prune 30%"):
        require_published_accuracies(rows)
