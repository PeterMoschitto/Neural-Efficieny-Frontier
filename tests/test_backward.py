"""Module 1.8: the chain rule walked through every layer."""

import numpy as np
import pytest

from nef.nn.backward import backward
from nef.nn.loss import mean_cross_entropy_from_logits
from nef.nn.mlp import MLPParameters, forward, initialize_parameters


def test_backward_matches_a_hand_walk_through_relu():
    # z1 = 1*0.5 + 0*(-1) = 0.5, so ReLU lets the whole signal through.
    # logits = 0.5 * [1, -1] = [0.5, -0.5]. True class 0, one example.
    # softmax probabilities are about (0.7311, 0.2689), and
    # ∂L/∂logits = probabilities − one_hot.
    params = MLPParameters(
        weights=(
            np.array([[0.5, -1.0]]),
            np.array([[1.0], [-1.0]]),
        ),
        biases=(np.zeros(1), np.zeros(2)),
    )
    x = np.array([[1.0, 0.0]])
    labels = np.array([0])
    _loss, grads = backward(x, labels, params)

    grad_logits = np.array([-0.2689414213699951, 0.2689414213699951])
    hidden = 0.5
    assert grads.weights[1] == pytest.approx(grad_logits.reshape(2, 1) * hidden)
    assert grads.biases[1] == pytest.approx(grad_logits)
    grad_hidden = grad_logits @ np.array([1.0, -1.0])
    assert grads.weights[0] == pytest.approx(np.array([[grad_hidden * 1.0, grad_hidden * 0.0]]))
    assert grads.biases[0] == pytest.approx(np.array([grad_hidden]))


def test_a_dead_relu_blocks_the_gradient():
    # The hidden pre-activation is -5 for every example, so ReLU outputs 0
    # and its derivative is 0. No gradient reaches the first layer. The second
    # layer's weights also see a zero activation. Its bias still moves, because
    # the logits are exactly that bias and the loss depends on them.
    params = MLPParameters(
        weights=(np.zeros((1, 2)), np.array([[1.0], [-1.0]])),
        biases=(np.array([-5.0]), np.zeros(2)),
    )
    x = np.ones((4, 2))
    # Every label is class 0. Equal counts of class 0 and class 1 would make
    # the average logit gradient zero, and the bias gradient would vanish for
    # that reason rather than because of ReLU.
    labels = np.zeros(4, dtype=np.int64)
    _loss, grads = backward(x, labels, params)
    assert grads.weights[0] == pytest.approx(0.0)
    assert grads.biases[0] == pytest.approx(0.0)
    assert grads.weights[1] == pytest.approx(0.0)
    assert np.max(np.abs(grads.biases[1])) > 0.1


def test_every_parameter_gradient_matches_central_differences():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(6, 5))
    labels = rng.integers(0, 3, size=6)
    params = initialize_parameters((5, 4, 3), seed=1)
    _loss, grads = backward(x, labels, params)

    def loss_of(candidate: MLPParameters) -> float:
        logits = forward(x, candidate).logits
        return mean_cross_entropy_from_logits(logits, labels)

    for layer, (weight_grad, bias_grad) in enumerate(zip(grads.weights, grads.biases)):
        assert weight_grad == pytest.approx(
            _numeric_weight_gradient(loss_of, params, layer), rel=1e-4, abs=1e-5
        )
        assert bias_grad == pytest.approx(
            _numeric_bias_gradient(loss_of, params, layer), rel=1e-4, abs=1e-5
        )


def _numeric_weight_gradient(loss_of, params: MLPParameters, layer: int, step: float = 1e-5):
    gradient = np.empty_like(params.weights[layer])
    for index in np.ndindex(gradient.shape):
        plus = [weight.copy() for weight in params.weights]
        minus = [weight.copy() for weight in params.weights]
        plus[layer][index] += step
        minus[layer][index] -= step
        high = loss_of(MLPParameters(tuple(plus), params.biases))
        low = loss_of(MLPParameters(tuple(minus), params.biases))
        gradient[index] = (high - low) / (2.0 * step)
    return gradient


def _numeric_bias_gradient(loss_of, params: MLPParameters, layer: int, step: float = 1e-5):
    gradient = np.empty_like(params.biases[layer])
    for index in np.ndindex(gradient.shape):
        plus = [bias.copy() for bias in params.biases]
        minus = [bias.copy() for bias in params.biases]
        plus[layer][index] += step
        minus[layer][index] -= step
        high = loss_of(MLPParameters(params.weights, tuple(plus)))
        low = loss_of(MLPParameters(params.weights, tuple(minus)))
        gradient[index] = (high - low) / (2.0 * step)
    return gradient
