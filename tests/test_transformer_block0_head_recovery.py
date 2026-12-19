"""Block-0 head recovery keeps the pinned budgets and the pruned shapes."""

from __future__ import annotations

import numpy as np
import pytest

from nef.bench.protocol import Measurement
from nef.transformer.block0_head_recovery import (
    LONGER_RECOVERY_STEPS,
    REFERENCE_RECOVERY_STEPS,
    ROW_NAMES,
    build_block0_head_recovery_configurations,
    require_reference_accuracy,
)
from nef.transformer.model import block_n_heads, initialize_transformer, predict


def test_recovery_budgets_are_the_pinned_counts():
    assert REFERENCE_RECOVERY_STEPS == 400
    assert LONGER_RECOVERY_STEPS == 800


def test_block0_head_recovery_rows_keep_one_site_shapes():
    params = initialize_transformer(seed=0)
    rng = np.random.default_rng(1)
    images = rng.random((16, 784))
    labels = rng.integers(0, 10, size=16)
    configs = build_block0_head_recovery_configurations(params, images, labels)
    assert [config.name for config in configs] == list(ROW_NAMES)
    by_name = {config.name: config for config in configs}
    longer = by_name["block 0 head prune 1 + recover 800"]
    assert block_n_heads(longer.params.blocks[0]) == 3
    assert block_n_heads(longer.params.blocks[1]) == 4
    assert longer.params.blocks[0].w_qkv.shape == (144, 64)
    assert longer.params.blocks[1].w_qkv.shape == (192, 64)
    assert longer.params.blocks[0].ffn.weights[0].shape[0] == 128
    assert predict(images[:2], longer.params).shape == (2, 10)


def test_reference_accuracy_gate_rejects_a_drifted_row():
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
            repeats=1,
            blas_threads="test",
        )

    rows = [
        row("baseline", 0.8744),
        row("ffn prune 30% + recover", 0.8688),
        row("block 0 head prune 1 + recover", 0.8500),
        row("block 0 head prune 1 + recover 800", 0.8660),
    ]
    with pytest.raises(SystemExit, match="0.8644"):
        require_reference_accuracy(rows)
