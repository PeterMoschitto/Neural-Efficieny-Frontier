"""Explicit thin FFN factors: shapes, product match, FLOPs, no mid-pair GELU."""

from __future__ import annotations

import numpy as np
import pytest

from nef.transformer.convert import low_rank_ffn
from nef.transformer.ffn import assert_no_gelu_between_paired_factors, factor_ffn
from nef.transformer.model import (
    dominant_flops,
    forward,
    initialize_transformer,
    parameter_list,
    parameters_from_list,
    predict,
)


def test_half_rank_factors_have_expected_shapes():
    params = initialize_transformer(seed=0)
    factored = low_rank_ffn(params, 0.5)
    for block in factored.blocks:
        assert block.ffn.activations == ("identity", "gelu", "identity", "identity")
        a1, b1, a2, b2 = block.ffn.weights
        assert a1.shape == (32, 64)
        assert b1.shape == (128, 32)
        assert a2.shape == (32, 128)
        assert b2.shape == (64, 32)
        assert_no_gelu_between_paired_factors(block.ffn)


def test_factored_forward_matches_reconstructed_dense_product():
    params = initialize_transformer(seed=1)
    dense = params.blocks[0].ffn
    factored = factor_ffn(dense, 0.5)
    rng = np.random.default_rng(2)
    x = rng.normal(size=(5, 64))
    # Manual: A1, B1, gelu, A2, B2
    a1, b1, a2, b2 = factored.weights
    bias1 = factored.biases[1]
    bias2 = factored.biases[3]
    reconstructed_expand = b1 @ a1
    reconstructed_project = b2 @ a2
    from nef.nn.linear import linear
    from nef.transformer.ops import gelu

    hidden = gelu(linear(x, reconstructed_expand, bias1))
    expected = linear(hidden, reconstructed_project, bias2)

    from nef.transformer.ffn import ffn_forward

    got, _, _ = ffn_forward(x, factored)
    assert got == pytest.approx(expected, abs=1e-9)


def test_factored_flops_are_below_dense():
    params = initialize_transformer(seed=0)
    dense_flops = dominant_flops(params)
    factored = low_rank_ffn(params, 0.5)
    factored_flops = dominant_flops(factored)
    assert factored_flops < dense_flops


def test_parameter_list_round_trips_factored_blocks():
    params = low_rank_ffn(initialize_transformer(seed=3), 0.5)
    restored = parameters_from_list(parameter_list(params))
    images = np.random.default_rng(4).random((3, 784))
    assert predict(images, restored) == pytest.approx(predict(images, params), abs=1e-12)


def test_quarter_rank_still_runs():
    params = low_rank_ffn(initialize_transformer(seed=5), 0.25)
    images = np.random.default_rng(6).random((2, 784))
    cache = forward(images, params)
    assert cache.probabilities.shape == (2, 10)
    for block in params.blocks:
        assert block.ffn.weights[0].shape[0] == 16
