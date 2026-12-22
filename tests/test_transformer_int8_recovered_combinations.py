"""INT8 of recovered combinations keeps the pinned budgets, shapes, and gates."""

from __future__ import annotations

import numpy as np
import pytest

from nef.bench.protocol import Measurement
from nef.transformer.convert import prune_heads_and_ffn
from nef.transformer.int8 import stored_bytes_int8
from nef.transformer.int8_recovered_combinations import (
    BOTH_BYTES,
    BOTH_FLOPS,
    BOTH_NAME,
    CHOICE_NAME,
    COMBINATION_BYTES,
    COMBINATION_FLOPS,
    COMBINATIONS,
    LONGER_STEPS,
    PUBLISHED_ACCURACIES,
    REFERENCE_STEPS,
    ROW_NAMES,
    build_int8_recovered_combination_configurations,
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
    assert {steps for _name, _acc, steps, *_rest in COMBINATIONS} == {400, 800}


def test_row_names_follow_the_pinned_order():
    assert ROW_NAMES[0] == "baseline"
    assert ROW_NAMES[1] == CHOICE_NAME
    assert len(ROW_NAMES) == 17
    assert ROW_NAMES[2] == BOTH_NAME
    assert ROW_NAMES[3] == f"int8 of {BOTH_NAME}"
    assert ROW_NAMES[4] == f"int8 scaled of {BOTH_NAME}"


def test_int8_recovered_combination_rows_keep_shapes():
    params = initialize_transformer(seed=0)
    rng = np.random.default_rng(1)
    images = rng.random((16, 784))
    labels = rng.integers(0, 10, size=16)
    configs = build_int8_recovered_combination_configurations(params, images, labels)
    assert [config.name for config in configs] == list(ROW_NAMES)
    by_name = {config.name: config for config in configs}

    both = by_name[BOTH_NAME]
    assert all(block_n_heads(block) == 3 for block in both.params.blocks)
    assert all(block.ffn.weights[0].shape[0] == 90 for block in both.params.blocks)
    assert dominant_flops(both.params) == BOTH_FLOPS
    assert parameter_bytes(both.params) == BOTH_BYTES
    assert predict(images[:2], both.params).shape == (2, 10)

    mixed = by_name["block 0 head prune 1 + block 1 ffn prune 30% + recover"]
    assert block_n_heads(mixed.params.blocks[0]) == 3
    assert block_n_heads(mixed.params.blocks[1]) == 4
    assert mixed.params.blocks[0].ffn.weights[0].shape[0] == 128
    assert mixed.params.blocks[1].ffn.weights[0].shape[0] == 90
    assert dominant_flops(mixed.params) == COMBINATION_FLOPS
    assert parameter_bytes(mixed.params) == COMBINATION_BYTES

    dequant = by_name[f"int8 of {BOTH_NAME}"]
    assert dequant.forward_path == "int8_dequant"
    assert dominant_flops(dequant.params) == BOTH_FLOPS
    assert parameter_bytes(dequant.params) == BOTH_BYTES

    scaled = by_name[f"int8 scaled of {BOTH_NAME}"]
    assert scaled.forward_path == "int8_scaled"
    assert scaled.int8 is not None
    assert dominant_flops(scaled.params) == BOTH_FLOPS
    assert stored_bytes_int8(scaled.int8) < BOTH_BYTES
    assert scaled.int8.patch.codes.dtype == np.int8
    assert scaled.int8.blocks[0].qkv.codes.shape[0] == 144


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
        *[
            row(name, accuracy)
            for name, accuracy in PUBLISHED_ACCURACIES.items()
        ],
    ]
    require_published_accuracies(good)
    bad = [
        row("baseline", 0.8744),
        *[
            row(name, 0.8600 if name == BOTH_NAME else accuracy)
            for name, accuracy in PUBLISHED_ACCURACIES.items()
        ],
    ]
    with pytest.raises(SystemExit, match="0.8678"):
        require_published_accuracies(bad)


def test_both_blocks_combination_matches_expected_constants():
    params = prune_heads_and_ffn(initialize_transformer(seed=2), 1, 0.3)
    assert all(block_n_heads(block) == 3 for block in params.blocks)
    assert dominant_flops(params) == BOTH_FLOPS
    assert parameter_bytes(params) == BOTH_BYTES
