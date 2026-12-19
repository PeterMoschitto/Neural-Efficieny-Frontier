"""Head prune combined with FFN width prune."""

from __future__ import annotations

import numpy as np

from nef.transformer.convert import prune_ffn, prune_heads, prune_heads_and_ffn, recover
from nef.transformer.model import (
    D_HEAD,
    D_MODEL,
    N_HEADS,
    block_n_heads,
    dominant_flops,
    initialize_transformer,
    predict,
)


def test_combined_prune_shrinks_heads_and_ffn():
    params = initialize_transformer(seed=0)
    heads = prune_heads(params, 1)
    ffn = prune_ffn(params, 0.3)
    combined = prune_heads_and_ffn(params, 1, 0.3)
    for block, head_block, ffn_block, combined_block in zip(
        params.blocks, heads.blocks, ffn.blocks, combined.blocks, strict=True
    ):
        assert block_n_heads(combined_block) == N_HEADS - 1
        assert combined_block.w_qkv.shape == (3 * (N_HEADS - 1) * D_HEAD, D_MODEL)
        assert combined_block.w_o.shape == (D_MODEL, (N_HEADS - 1) * D_HEAD)
        assert np.array_equal(combined_block.w_qkv, head_block.w_qkv)
        assert np.array_equal(combined_block.w_o, head_block.w_o)
        assert combined_block.ffn.weights[0].shape[0] == ffn_block.ffn.weights[0].shape[0]
        assert combined_block.ffn.weights[0].shape[0] < block.ffn.weights[0].shape[0]
        assert np.array_equal(combined_block.ffn.weights[0], ffn_block.ffn.weights[0])


def test_combined_prune_predicts_and_cuts_more_flops_than_either_alone():
    params = initialize_transformer(seed=1)
    combined = prune_heads_and_ffn(params, 2, 0.3)
    images = np.random.default_rng(2).random((3, 784))
    probabilities = predict(images, combined)
    assert probabilities.shape == (3, 10)
    assert dominant_flops(combined) < dominant_flops(prune_heads(params, 2))
    assert dominant_flops(combined) < dominant_flops(prune_ffn(params, 0.3))


def test_recovery_runs_on_combined_prune():
    params = initialize_transformer(seed=3)
    combined = prune_heads_and_ffn(params, 1, 0.3)
    rng = np.random.default_rng(4)
    images = rng.random((16, 784))
    labels = rng.integers(0, 10, size=16)
    recovered = recover(combined, images, labels, steps=2, batch_size=8)
    assert block_n_heads(recovered.blocks[0]) == 3
    assert recovered.blocks[0].ffn.weights[0].shape[0] == combined.blocks[0].ffn.weights[0].shape[0]
    assert predict(images[:2], recovered).shape == (2, 10)
