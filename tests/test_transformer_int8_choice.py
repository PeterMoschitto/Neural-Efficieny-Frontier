"""INT8 of the floor choice keeps the pinned budget, shapes, and gates."""

from __future__ import annotations

import numpy as np
import pytest

from nef.bench.protocol import Measurement
from nef.transformer.convert import prune_ffn
from nef.transformer.int8_choice import (
    CHOICE_NAME,
    DEQUANT_NAME,
    EXPECTED_FFN_WIDTH,
    EXPECTED_FLOAT_BYTES,
    EXPECTED_FLOPS,
    PUBLISHED_CHOICE_ACCURACY,
    RECOVERY_STEPS,
    ROW_NAMES,
    SCALED_NAME,
    build_int8_choice_configurations,
    require_published_accuracies,
)
from nef.transformer.int8 import stored_bytes_int8
from nef.transformer.model import (
    dominant_flops,
    initialize_transformer,
    parameter_bytes,
    predict,
)


def test_recovery_budget_is_the_pinned_count():
    assert RECOVERY_STEPS == 400


def test_int8_choice_rows_keep_shapes():
    params = initialize_transformer(seed=0)
    rng = np.random.default_rng(1)
    images = rng.random((16, 784))
    labels = rng.integers(0, 10, size=16)
    configs = build_int8_choice_configurations(params, images, labels)
    assert [config.name for config in configs] == list(ROW_NAMES)
    by_name = {config.name: config for config in configs}

    choice = by_name[CHOICE_NAME]
    assert all(
        block.ffn.weights[0].shape[0] == EXPECTED_FFN_WIDTH for block in choice.params.blocks
    )
    assert dominant_flops(choice.params) == EXPECTED_FLOPS
    assert parameter_bytes(choice.params) == EXPECTED_FLOAT_BYTES
    assert predict(images[:2], choice.params).shape == (2, 10)

    dequant = by_name[DEQUANT_NAME]
    assert dequant.forward_path == "int8_dequant"
    assert dominant_flops(dequant.params) == EXPECTED_FLOPS
    assert parameter_bytes(dequant.params) == EXPECTED_FLOAT_BYTES

    scaled = by_name[SCALED_NAME]
    assert scaled.forward_path == "int8_scaled"
    assert scaled.int8 is not None
    assert dominant_flops(scaled.params) == EXPECTED_FLOPS
    assert stored_bytes_int8(scaled.int8) < EXPECTED_FLOAT_BYTES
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
        row(CHOICE_NAME, PUBLISHED_CHOICE_ACCURACY),
        row(DEQUANT_NAME, 0.8680),
        row(SCALED_NAME, 0.8680),
    ]
    require_published_accuracies(good)
    bad = [
        row("baseline", 0.8744),
        row(CHOICE_NAME, 0.8600),
        row(DEQUANT_NAME, 0.8680),
        row(SCALED_NAME, 0.8680),
    ]
    with pytest.raises(SystemExit, match="0.8688"):
        require_published_accuracies(bad)


def test_prune_30_width_matches_expected_constant():
    params = prune_ffn(initialize_transformer(seed=2), 0.3)
    assert params.blocks[0].ffn.weights[0].shape[0] == EXPECTED_FFN_WIDTH
    assert dominant_flops(params) == EXPECTED_FLOPS
    assert parameter_bytes(params) == EXPECTED_FLOAT_BYTES
