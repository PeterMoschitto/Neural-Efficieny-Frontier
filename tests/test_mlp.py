"""Modules 1.3 and 1.5: the Fashion-MNIST MLP and its forward pass."""

import numpy as np
import pytest

from nef.nn.mlp import (
    MLPParameters,
    count_parameters,
    forward,
    initialize_mlp,
    layer_sizes,
)


def test_architecture_is_784_128_64_10():
    assert layer_sizes() == (784, 128, 64, 10)
    params = initialize_mlp(seed=0)
    assert [weight.shape for weight in params.weights] == [(128, 784), (64, 128), (10, 64)]
    assert [bias.shape for bias in params.biases] == [(128,), (64,), (10,)]
    assert all(np.all(bias == 0.0) for bias in params.biases)
    # 128*784 + 128 + 64*128 + 64 + 10*64 + 10
    assert count_parameters(params) == 109_386


def test_initialization_is_determined_by_the_seed():
    first = initialize_mlp(seed=7)
    second = initialize_mlp(seed=7)
    other = initialize_mlp(seed=8)
    assert first.weights[0] == pytest.approx(second.weights[0])
    assert not np.allclose(first.weights[0], other.weights[0])


def test_hidden_weights_use_he_variance():
    weights = initialize_mlp(seed=1).weights[0]
    # He: Var(W) = 2 / fan_in, and this matrix has 100_352 samples.
    assert weights.var() == pytest.approx(2.0 / 784, rel=0.05)


def test_parameters_are_copied_out_of_the_caller_arrays():
    weight = np.array([[1.0, 2.0]])
    bias = np.array([0.5])
    params = MLPParameters((weight,), (bias,))
    weight[0, 0] = 99.0
    assert params.weights[0][0, 0] == pytest.approx(1.0)


def test_forward_applies_relu_between_layers_and_not_after_the_last():
    # Hidden pre-activation is 1*1 + (-2)*1 = -1, so ReLU outputs 0.
    # Logits are then just the output bias. Without ReLU they would be
    # [-1.5, -3.5].
    params = MLPParameters(
        weights=(
            np.array([[1.0, 1.0]]),
            np.array([[2.0], [3.0]]),
        ),
        biases=(
            np.array([0.0]),
            np.array([0.5, -0.5]),
        ),
    )
    result = forward(np.array([[1.0, -2.0]]), params)
    assert result.pre_activations[0] == pytest.approx(np.array([[-1.0]]))
    assert result.hidden_activations[0] == pytest.approx(np.array([[0.0]]))
    assert result.logits == pytest.approx(np.array([[0.5, -0.5]]))
    expected = np.exp(np.array([0.0, -1.0]))
    expected = expected / expected.sum()
    assert result.probabilities[0] == pytest.approx(expected)


def test_a_network_with_one_layer_keeps_negative_logits():
    params = MLPParameters(
        weights=(np.array([[-1.0, 0.0], [0.0, 1.0]]),),
        biases=(np.zeros(2),),
    )
    result = forward(np.array([[2.0, 3.0]]), params)
    assert result.hidden_activations == ()
    assert result.logits == pytest.approx(np.array([[-2.0, 3.0]]))


def test_fashion_mnist_forward_returns_one_distribution_per_example():
    params = initialize_mlp(seed=0)
    result = forward(np.zeros((4, 784)), params)
    assert result.probabilities.shape == (4, 10)
    assert np.isfinite(result.probabilities).all()
    assert result.probabilities.sum(axis=1) == pytest.approx(np.ones(4))
