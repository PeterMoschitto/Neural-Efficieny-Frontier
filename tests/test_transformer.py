"""Patch transformer: shapes, attention, overfit, gradient check."""

from __future__ import annotations

import numpy as np
import pytest

from nef.transformer.attention import attention_forward, merge_heads, split_heads
from nef.transformer.model import (
    D_MODEL,
    N_HEADS,
    SEQ_LEN,
    backward,
    forward,
    initialize_transformer,
    parameter_list,
    parameters_from_list,
    predict,
)
from nef.transformer.ops import gelu, gelu_backward
from nef.transformer.optim import ListAdam
from nef.transformer.patches import N_PATCHES, PATCH_DIM, extract_patches


def test_extract_patches_shapes():
    images = np.arange(2 * 784, dtype=np.float64).reshape(2, 784)
    patches = extract_patches(images)
    assert patches.shape == (2, N_PATCHES, PATCH_DIM)
    # First patch of first image is the top-left 7x7 of the 28x28 grid.
    grid = images[0].reshape(28, 28)
    expected = grid[:7, :7].reshape(-1)
    assert patches[0, 0] == pytest.approx(expected)


def test_split_and_merge_heads_round_trip():
    x = np.random.default_rng(0).normal(size=(3, 5, D_MODEL))
    assert merge_heads(split_heads(x, N_HEADS)) == pytest.approx(x)


def test_attention_output_shape():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2, SEQ_LEN, D_MODEL))
    w_qkv = rng.normal(size=(3 * D_MODEL, D_MODEL)) * 0.02
    b_qkv = np.zeros(3 * D_MODEL)
    w_o = rng.normal(size=(D_MODEL, D_MODEL)) * 0.02
    b_o = np.zeros(D_MODEL)
    out, cache = attention_forward(x, w_qkv, b_qkv, w_o, b_o, N_HEADS)
    assert out.shape == x.shape
    assert cache.weights.shape == (2, N_HEADS, SEQ_LEN, SEQ_LEN)
    assert cache.weights.sum(axis=-1) == pytest.approx(np.ones((2, N_HEADS, SEQ_LEN)))


def test_gelu_backward_matches_central_differences():
    x = np.array([-1.0, -0.2, 0.0, 0.3, 1.5])
    grad_y = np.ones_like(x)
    numeric = np.zeros_like(x)
    eps = 1e-5
    for index in range(x.size):
        left = x.copy()
        right = x.copy()
        left[index] -= eps
        right[index] += eps
        numeric[index] = (gelu(right)[index] - gelu(left)[index]) / (2 * eps)
    assert gelu_backward(x, grad_y) == pytest.approx(numeric, rel=1e-4, abs=1e-5)


def test_forward_shapes_and_probabilities():
    params = initialize_transformer(seed=0)
    images = np.random.default_rng(2).random((4, 784))
    cache = forward(images, params)
    assert cache.logits.shape == (4, 10)
    assert cache.probabilities.shape == (4, 10)
    assert cache.probabilities.sum(axis=1) == pytest.approx(np.ones(4))


def test_tiny_batch_overfits():
    params = initialize_transformer(seed=0)
    arrays = parameter_list(params)
    optimizer = ListAdam(learning_rate=1e-2)
    rng = np.random.default_rng(3)
    images = rng.random((8, 784))
    labels = np.arange(8) % 10
    for _step in range(60):
        current = parameters_from_list(arrays)
        cache = forward(images, current)
        grads = backward(cache, current, labels)
        arrays = optimizer.step(arrays, grads)
    final = parameters_from_list(arrays)
    probabilities = predict(images, final)
    assert np.mean(np.argmax(probabilities, axis=1) == labels) >= 0.875


def test_classifier_bias_gradient_matches_finite_difference():
    params = initialize_transformer(seed=4)
    images = np.random.default_rng(5).random((3, 784))
    labels = np.array([1, 2, 3])
    cache = forward(images, params)
    grads = backward(cache, params, labels)
    arrays = parameter_list(params)
    # classifier bias is the last array
    grad_b = grads[-1]
    numeric = np.zeros_like(grad_b)
    eps = 1e-5
    from nef.nn.loss import mean_cross_entropy

    for index in range(grad_b.size):
        left = [array.copy() for array in arrays]
        right = [array.copy() for array in arrays]
        left[-1][index] -= eps
        right[-1][index] += eps
        loss_left = mean_cross_entropy(
            forward(images, parameters_from_list(left)).probabilities, labels
        )
        loss_right = mean_cross_entropy(
            forward(images, parameters_from_list(right)).probabilities, labels
        )
        numeric[index] = (loss_right - loss_left) / (2 * eps)
    assert grad_b == pytest.approx(numeric, rel=1e-3, abs=1e-5)
