"""Longer recovery keeps the pinned budgets and the pruned shapes."""

from __future__ import annotations

import numpy as np

from nef.transformer.convert import prune_ffn, recover
from nef.transformer.longer_recovery import (
    LONGER_RECOVERY_STEPS,
    REFERENCE_RECOVERY_STEPS,
    ROW_NAMES,
    build_longer_recovery_configurations,
)
from nef.transformer.model import block_n_heads, initialize_transformer, predict


def test_recovery_budgets_are_the_pinned_counts():
    assert REFERENCE_RECOVERY_STEPS == 400
    assert LONGER_RECOVERY_STEPS == 800


def test_longer_recovery_rows_keep_head_and_ffn_shapes():
    params = initialize_transformer(seed=0)
    rng = np.random.default_rng(1)
    images = rng.random((16, 784))
    labels = rng.integers(0, 10, size=16)
    configs = build_longer_recovery_configurations(params, images, labels)
    assert [config.name for config in configs] == list(ROW_NAMES)
    expected_ffn = prune_ffn(params, 0.3).blocks[0].ffn.weights[0].shape[0]
    by_name = {config.name: config for config in configs}
    head = by_name["head prune 1 + recover 800"]
    combined = by_name["head prune 1 + ffn prune 30% + recover 800"]
    assert block_n_heads(head.params.blocks[0]) == 3
    assert head.params.blocks[0].ffn.weights[0].shape[0] == params.blocks[0].ffn.weights[0].shape[0]
    assert block_n_heads(combined.params.blocks[0]) == 3
    assert combined.params.blocks[0].ffn.weights[0].shape[0] == expected_ffn
    assert predict(images[:2], combined.params).shape == (2, 10)


def test_eight_hundred_steps_is_a_longer_update_than_four_hundred():
    params = initialize_transformer(seed=2)
    pruned = prune_ffn(params, 0.3)
    rng = np.random.default_rng(3)
    images = rng.random((32, 784))
    labels = rng.integers(0, 10, size=32)
    short = recover(pruned, images, labels, steps=4, batch_size=8)
    long = recover(pruned, images, labels, steps=8, batch_size=8)
    assert short.blocks[0].ffn.weights[0].shape == long.blocks[0].ffn.weights[0].shape
    assert not np.array_equal(short.classifier_w, long.classifier_w)
