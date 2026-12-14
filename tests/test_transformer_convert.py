"""Transformer FFN prune, low-rank reconstruction, and INT8 dequant."""

from __future__ import annotations

import numpy as np
import pytest

from nef.transformer.convert import int8_dequant, low_rank_ffn, prune_ffn
from nef.transformer.model import initialize_transformer, predict


def test_ffn_prune_shrinks_hidden_width_only():
    params = initialize_transformer(seed=0)
    pruned = prune_ffn(params, 0.25)
    for block, pruned_block in zip(params.blocks, pruned.blocks):
        assert pruned_block.w_ff1.shape[0] < block.w_ff1.shape[0]
        assert pruned_block.w_ff1.shape[0] == pruned_block.w_ff2.shape[1]
        assert pruned_block.w_qkv.shape == block.w_qkv.shape
        assert pruned_block.w_o.shape == block.w_o.shape


def test_ffn_prune_rejects_fraction_one():
    params = initialize_transformer(seed=0)
    with pytest.raises(ValueError, match="fraction"):
        prune_ffn(params, 1.0)


def test_low_rank_ffn_keeps_shapes_and_runs():
    params = initialize_transformer(seed=1)
    converted = low_rank_ffn(params, 0.5)
    for block, converted_block in zip(params.blocks, converted.blocks):
        assert converted_block.w_ff1.shape == block.w_ff1.shape
        assert converted_block.w_ff2.shape == block.w_ff2.shape
    images = np.random.default_rng(2).random((2, 784))
    probabilities = predict(images, converted)
    assert probabilities.shape == (2, 10)


def test_int8_dequant_stays_close_on_random_batch():
    params = initialize_transformer(seed=3)
    converted = int8_dequant(params)
    images = np.random.default_rng(4).random((5, 784))
    left = predict(images, params)
    right = predict(images, converted)
    # Weight-only INT8 should not move probabilities far on an untrained net.
    assert right == pytest.approx(left, abs=0.05)
