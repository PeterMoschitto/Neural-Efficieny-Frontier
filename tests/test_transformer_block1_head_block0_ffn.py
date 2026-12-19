"""Block-1 head and block-0 FFN prune keeps the pinned shapes and gates."""

from __future__ import annotations

import numpy as np
import pytest

from nef.bench.protocol import Measurement
from nef.transformer.block1_head_block0_ffn import (
    COMBINED_NAME,
    EXPECTED_BYTES,
    EXPECTED_FLOPS,
    ROW_NAMES,
    build_block1_head_block0_ffn_configurations,
    combine_block1_head_and_block0_ffn,
    require_published_accuracies,
)
from nef.transformer.convert import RECOVERY_STEPS, prune_ffn_block, prune_heads_block
from nef.transformer.model import (
    block_n_heads,
    dominant_flops,
    initialize_transformer,
    parameter_bytes,
    predict,
)


def test_recovery_budget_stays_400():
    assert RECOVERY_STEPS == 400


def test_combined_shapes_flops_and_bytes():
    params = initialize_transformer(seed=0)
    combined = combine_block1_head_and_block0_ffn(params)
    opposite = prune_heads_block(prune_ffn_block(params, 0, 0.3), 1, 1)
    assert block_n_heads(combined.blocks[0]) == 4
    assert block_n_heads(combined.blocks[1]) == 3
    assert combined.blocks[0].w_qkv.shape == (192, 64)
    assert combined.blocks[1].w_qkv.shape == (144, 64)
    assert combined.blocks[1].w_o.shape == (64, 48)
    assert combined.blocks[0].ffn.weights[0].shape[0] == 90
    assert combined.blocks[1].ffn.weights[0].shape[0] == 128
    assert dominant_flops(combined) == EXPECTED_FLOPS
    assert parameter_bytes(combined) == EXPECTED_BYTES
    assert np.array_equal(combined.blocks[1].w_o, opposite.blocks[1].w_o)
    assert np.array_equal(combined.blocks[0].ffn.weights[1], opposite.blocks[0].ffn.weights[1])
    assert EXPECTED_FLOPS > 2147072
    assert EXPECTED_FLOPS < 2312448
    assert EXPECTED_FLOPS < 2320064


def test_mixed_site_rows_keep_shapes_after_recovery():
    params = initialize_transformer(seed=0)
    rng = np.random.default_rng(1)
    images = rng.random((16, 784))
    labels = rng.integers(0, 10, size=16)
    configs = build_block1_head_block0_ffn_configurations(params, images, labels)
    assert [config.name for config in configs] == list(ROW_NAMES)
    by_name = {config.name: config for config in configs}
    recovered = by_name[f"{COMBINED_NAME} + recover"]
    assert block_n_heads(recovered.params.blocks[1]) == 3
    assert recovered.params.blocks[0].ffn.weights[0].shape[0] == 90
    assert predict(images[:2], recovered.params).shape == (2, 10)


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
            repeats=1,
            blas_threads="test",
        )

    rows = [
        row("baseline", 0.8744),
        row("ffn prune 30% + recover", 0.8688),
        row("block 0 ffn prune 30%", 0.8400),
        row("block 1 head prune 1 + recover", 0.8678),
        row(COMBINED_NAME, 0.8600),
        row(f"{COMBINED_NAME} + recover", 0.8660),
    ]
    with pytest.raises(SystemExit, match="0.8529"):
        require_published_accuracies(rows)
