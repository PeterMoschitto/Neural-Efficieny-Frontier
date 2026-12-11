"""Module 1.9: SGD, Adam, and a tiny set of batches that must be memorized."""

import numpy as np
import pytest

from nef.nn.backward import ParameterGradients, backward
from nef.nn.metrics import loss_and_accuracy
from nef.nn.mlp import MLPParameters, initialize_parameters
from nef.nn.optim import Adam, SGD


def test_sgd_rejects_a_non_positive_learning_rate():
    with pytest.raises(ValueError, match="positive"):
        SGD(0.0)
    with pytest.raises(ValueError, match="positive"):
        SGD(-0.1)


def test_adam_rejects_a_beta_outside_the_open_upper_bound():
    with pytest.raises(ValueError, match="betas"):
        Adam(beta1=1.0)
    with pytest.raises(ValueError, match="positive"):
        Adam(learning_rate=-1.0)
    with pytest.raises(ValueError, match="epsilon"):
        Adam(epsilon=0.0)


def test_sgd_subtracts_the_scaled_gradient_and_keeps_the_old_weights():
    params = MLPParameters((np.array([[1.0, -2.0]]),), (np.array([0.5]),))
    grads = ParameterGradients((np.array([[0.2, -0.4]]),), (np.array([0.1]),))
    updated = SGD(learning_rate=0.1).step(params, grads)
    assert updated.weights[0] == pytest.approx(np.array([[0.98, -1.96]]))
    assert updated.biases[0] == pytest.approx(np.array([0.49]))
    assert params.weights[0] == pytest.approx(np.array([[1.0, -2.0]]))


def test_adam_first_step_matches_the_bias_corrected_formula():
    # At step 1 the bias correction cancels, so m̂ = g and v̂ = g².
    # The update is lr * g / (|g| + ε).
    params = MLPParameters((np.array([[1.0, -2.0]]),), (np.array([0.5]),))
    gradient = np.array([[0.2, -0.4]])
    grads = ParameterGradients((gradient,), (np.array([0.1]),))
    optimizer = Adam(learning_rate=0.01)
    updated = optimizer.step(params, grads)
    expected = params.weights[0] - 0.01 * gradient / (np.abs(gradient) + 1e-8)
    assert updated.weights[0] == pytest.approx(expected)
    assert optimizer.step_count == 1


def test_adam_second_step_uses_the_stored_moments():
    # A constant gradient is a special case: bias correction makes every step
    # identical. Two different gradients force the moments to remember step 1.
    params = MLPParameters((np.array([[1.0, -2.0]]),), (np.array([0.5]),))
    first_gradient = np.array([[0.2, -0.4]])
    second_gradient = np.array([[-0.3, 0.1]])
    optimizer = Adam(learning_rate=0.01)
    optimizer.step(params, ParameterGradients((first_gradient,), (np.array([0.1]),)))
    second = optimizer.step(
        params, ParameterGradients((second_gradient,), (np.array([-0.2]),))
    )
    beta1, beta2, learning_rate, epsilon = 0.9, 0.999, 0.01, 1e-8
    moment = (1.0 - beta1) * first_gradient
    variance = (1.0 - beta2) * first_gradient**2
    moment = beta1 * moment + (1.0 - beta1) * second_gradient
    variance = beta2 * variance + (1.0 - beta2) * second_gradient**2
    corrected_moment = moment / (1.0 - beta1**2)
    corrected_variance = variance / (1.0 - beta2**2)
    expected = params.weights[0] - learning_rate * corrected_moment / (
        np.sqrt(corrected_variance) + epsilon
    )
    assert second.weights[0] == pytest.approx(expected)


def test_adam_memorizes_a_fixed_handful_of_batches():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(48, 8))
    labels = rng.integers(0, 4, size=48)
    params = initialize_parameters((8, 32, 4), seed=0)
    optimizer = Adam(learning_rate=0.05)
    initial_loss, _initial_accuracy = loss_and_accuracy(x, labels, params, batch_size=48)
    for _step in range(200):
        _loss, grads = backward(x, labels, params)
        params = optimizer.step(params, grads)
    final_loss, final_accuracy = loss_and_accuracy(x, labels, params, batch_size=48)
    assert final_loss < initial_loss
    assert final_loss < 0.05
    assert final_accuracy == pytest.approx(1.0)


def test_adam_reaches_a_lower_loss_than_the_same_number_of_sgd_steps():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(48, 8))
    labels = rng.integers(0, 4, size=48)
    start = initialize_parameters((8, 32, 4), seed=2)

    def run(optimizer, steps: int) -> float:
        params = start
        for _step in range(steps):
            _loss, grads = backward(x, labels, params)
            params = optimizer.step(params, grads)
        loss, _accuracy = loss_and_accuracy(x, labels, params, batch_size=48)
        return loss

    sgd_loss = run(SGD(learning_rate=0.1), steps=40)
    adam_loss = run(Adam(learning_rate=0.05), steps=40)
    assert adam_loss < sgd_loss
