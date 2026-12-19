"""Structured attention-head pruning for the patch transformer."""

from __future__ import annotations

import numpy as np
import pytest

from nef.transformer.convert import prune_heads, recover
from nef.transformer.model import (
    D_HEAD,
    D_MODEL,
    N_HEADS,
    block_n_heads,
    dominant_flops,
    initialize_transformer,
    predict,
)


def test_head_prune_one_shrinks_attention_maps_only():
    params = initialize_transformer(seed=0)
    pruned = prune_heads(params, 1)
    for block, pruned_block in zip(params.blocks, pruned.blocks):
        assert block_n_heads(pruned_block) == N_HEADS - 1
        assert pruned_block.w_qkv.shape == (3 * (N_HEADS - 1) * D_HEAD, D_MODEL)
        assert pruned_block.w_o.shape == (D_MODEL, (N_HEADS - 1) * D_HEAD)
        assert pruned_block.ffn.weights[0].shape == block.ffn.weights[0].shape
        assert pruned.classifier_w.shape == params.classifier_w.shape


def test_head_prune_rejects_dropping_all_heads():
    params = initialize_transformer(seed=1)
    with pytest.raises(ValueError, match="cannot drop"):
        prune_heads(params, N_HEADS)


def test_head_pruned_net_predicts_and_cuts_flops():
    params = initialize_transformer(seed=2)
    pruned = prune_heads(params, 2)
    images = np.random.default_rng(3).random((3, 784))
    probabilities = predict(images, pruned)
    assert probabilities.shape == (3, 10)
    assert dominant_flops(pruned) < dominant_flops(params)


def test_recovery_runs_on_three_head_net():
    params = initialize_transformer(seed=4)
    pruned = prune_heads(params, 1)
    rng = np.random.default_rng(5)
    images = rng.random((16, 784))
    labels = rng.integers(0, 10, size=16)
    recovered = recover(pruned, images, labels, steps=2, batch_size=8)
    assert block_n_heads(recovered.blocks[0]) == 3
    assert predict(images[:2], recovered).shape == (2, 10)
