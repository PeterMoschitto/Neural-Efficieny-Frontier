"""INT8 of recovered single-site rows keeps the pinned budgets, shapes, and gates."""

from __future__ import annotations

import numpy as np
import pytest

from nef.bench.protocol import Measurement
from nef.transformer.convert import prune_ffn_block, prune_heads, prune_heads_block
from nef.transformer.int8 import stored_bytes_int8
from nef.transformer.int8_recovered_single_site import (
    CHOICE_NAME,
    LONGER_STEPS,
    PUBLISHED_ACCURACIES,
    RECOVERED,
    REFERENCE_STEPS,
    ROW_NAMES,
    build_int8_recovered_single_site_configurations,
    require_published_accuracies,
)
from nef.transformer.model import (
    block_n_heads,
    dominant_flops,
    initialize_transformer,
    parameter_bytes,
    predict,
)


def test_recovery_budgets_are_the_pinned_counts():
    assert REFERENCE_STEPS == 400
    assert LONGER_STEPS == 800
    assert {steps for _name, _acc, steps, *_rest in RECOVERED} == {400, 800}
    assert len(ROW_NAMES) == 29


def test_row_names_follow_the_pinned_order():
    assert ROW_NAMES[0] == "baseline"
    assert ROW_NAMES[1] == CHOICE_NAME
    assert ROW_NAMES[2] == "block 0 ffn prune 10% + recover"
    assert ROW_NAMES[3] == "int8 of block 0 ffn prune 10% + recover"
    assert ROW_NAMES[-1] == "int8 scaled of head prune 1 + recover 800"
    assert "block 0 head prune 1 + recover" not in ROW_NAMES


def test_int8_recovered_single_site_rows_keep_shapes():
    params = initialize_transformer(seed=0)
    rng = np.random.default_rng(1)
    images = rng.random((16, 784))
    labels = rng.integers(0, 10, size=16)
    configs = build_int8_recovered_single_site_configurations(params, images, labels)
    assert [config.name for config in configs] == list(ROW_NAMES)
    by_name = {config.name: config for config in configs}

    pruned = by_name["block 0 ffn prune 30% + recover"]
    assert all(block_n_heads(block) == 4 for block in pruned.params.blocks)
    assert pruned.params.blocks[0].ffn.weights[0].shape[0] == 90
    assert pruned.params.blocks[1].ffn.weights[0].shape[0] == 128
    assert dominant_flops(pruned.params) == 2312448
    assert parameter_bytes(pruned.params) == 537376
    assert predict(images[:2], pruned.params).shape == (2, 10)

    heads = by_name["block 1 head prune 1 + recover"]
    assert block_n_heads(heads.params.blocks[0]) == 4
    assert block_n_heads(heads.params.blocks[1]) == 3
    assert dominant_flops(heads.params) == 2320064
    assert parameter_bytes(heads.params) == 543440

    both = by_name["head prune 1 + recover 800"]
    assert all(block_n_heads(block) == 3 for block in both.params.blocks)
    assert dominant_flops(both.params) == 2162304
    assert parameter_bytes(both.params) == 510288

    dequant = by_name["int8 of block 0 ffn prune 30% + recover"]
    assert dequant.forward_path == "int8_dequant"
    assert dominant_flops(dequant.params) == 2312448
    assert parameter_bytes(dequant.params) == 537376

    scaled = by_name["int8 scaled of block 0 ffn prune 30% + recover"]
    assert scaled.forward_path == "int8_scaled"
    assert scaled.int8 is not None
    assert dominant_flops(scaled.params) == 2312448
    assert stored_bytes_int8(scaled.int8) < 537376
    assert scaled.int8.patch.codes.dtype == np.int8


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
        *[row(name, accuracy) for name, accuracy in PUBLISHED_ACCURACIES.items()],
    ]
    require_published_accuracies(good)
    bad = [
        row("baseline", 0.8744),
        *[
            row(
                name,
                0.8600 if name == "block 1 head prune 1 + recover" else accuracy,
            )
            for name, accuracy in PUBLISHED_ACCURACIES.items()
        ],
    ]
    with pytest.raises(SystemExit, match="0.8678"):
        require_published_accuracies(bad)


def test_single_site_conversions_match_the_pinned_counts():
    params = initialize_transformer(seed=2)
    block0 = prune_ffn_block(params, 0, 0.3)
    assert block0.blocks[0].ffn.weights[0].shape[0] == 90
    assert block0.blocks[1].ffn.weights[0].shape[0] == 128
    assert dominant_flops(block0) == 2312448
    head = prune_heads_block(params, 0, 1)
    assert block_n_heads(head.blocks[0]) == 3
    assert block_n_heads(head.blocks[1]) == 4
    both = prune_heads(params, 1)
    assert all(block_n_heads(block) == 3 for block in both.blocks)
    assert dominant_flops(both) == 2162304
