"""Module 1.2: a layer is one weighted sum per output unit."""

import numpy as np
import pytest

from nef.nn.linear import linear, linear_backward
from nef.nn.neuron import pre_activation


def test_linear_matches_the_single_neuron_on_one_row():
    x = np.array([[1.0, 2.0, 3.0]])
    w = np.array([[0.5, -1.0, 0.25]])
    b = np.array([0.1])
    layer = linear(x, w, b)
    neuron = pre_activation(x[0], w[0], b=0.1)
    assert layer.shape == (1, 1)
    assert layer[0, 0] == pytest.approx(neuron)
    assert layer[0, 0] == pytest.approx(-0.65)


def test_linear_computes_each_output_unit_and_each_example():
    # Row of W is one neuron. Unit 0 on example 0: 1*0.5 + 2*(-1) + 0.1 = -1.4
    # Unit 1 on example 0: 1*0.25 + 2*0.5 + -0.2 = 1.05
    # Unit 0 on example 1: 0*0.5 + -1*(-1) + 0.1 = 1.1
    # Unit 1 on example 1: 0*0.25 + -1*0.5 + -0.2 = -0.7
    x = np.array([[1.0, 2.0], [0.0, -1.0]])
    w = np.array([[0.5, -1.0], [0.25, 0.5]])
    b = np.array([0.1, -0.2])
    expected = np.array([[-1.4, 1.05], [1.1, -0.7]])
    assert linear(x, w, b) == pytest.approx(expected)


def test_linear_rejects_a_one_dimensional_batch():
    with pytest.raises(ValueError, match="batch, in"):
        linear(np.array([1.0, 2.0]), np.ones((1, 2)), np.zeros(1))


def test_linear_backward_matches_a_hand_derived_batch():
    x = np.array([[1.0, 2.0], [0.0, -1.0]])
    w = np.array([[0.5, -1.0], [0.25, 0.5]])
    grad_y = np.array([[0.5, -1.0], [1.0, 0.0]])
    grad_w, grad_b, grad_x = linear_backward(x, w, grad_y)
    assert grad_w == pytest.approx(np.array([[0.5, 0.0], [-1.0, -2.0]]))
    assert grad_b == pytest.approx(np.array([1.5, -1.0]))
    assert grad_x == pytest.approx(np.array([[0.0, -1.0], [0.5, -1.0]]))


def test_linear_backward_matches_central_differences():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 4))
    w = rng.normal(size=(2, 4))
    b = rng.normal(size=2)

    def loss(weights: np.ndarray, bias: np.ndarray) -> float:
        return float(np.sum(linear(x, weights, bias) ** 2))

    y = linear(x, w, b)
    grad_y = 2.0 * y
    grad_w, grad_b, grad_x = linear_backward(x, w, grad_y)
    assert grad_w == pytest.approx(_numeric_gradient(lambda weight: loss(weight, b), w))
    assert grad_b == pytest.approx(_numeric_gradient(lambda bias: loss(w, bias), b))

    def loss_of_input(inputs: np.ndarray) -> float:
        return float(np.sum(linear(inputs, w, b) ** 2))

    assert grad_x == pytest.approx(_numeric_gradient(loss_of_input, x))


def _numeric_gradient(function, value: np.ndarray, step: float = 1e-6) -> np.ndarray:
    gradient = np.empty_like(value, dtype=np.float64)
    for index in np.ndindex(value.shape):
        plus = value.copy()
        minus = value.copy()
        plus[index] += step
        minus[index] -= step
        gradient[index] = (function(plus) - function(minus)) / (2.0 * step)
    return gradient
