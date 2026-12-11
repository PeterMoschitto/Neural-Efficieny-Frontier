"""Modules 1.6 and 1.7: cross-entropy, and the local gradient through softmax."""

import numpy as np
import pytest

from nef.nn.loss import (
    mean_cross_entropy,
    mean_cross_entropy_from_logits,
    softmax_cross_entropy_backward,
)


def test_uniform_prediction_over_ten_classes_has_loss_ln_10():
    probabilities = np.full((3, 10), 0.1)
    labels = np.array([0, 4, 9])
    assert mean_cross_entropy(probabilities, labels) == pytest.approx(np.log(10.0))


def test_a_certain_correct_prediction_has_loss_zero():
    probabilities = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    labels = np.array([0, 1])
    assert mean_cross_entropy(probabilities, labels) == pytest.approx(0.0)


def test_a_correct_probability_of_zero_is_an_infinite_loss():
    probabilities = np.array([[0.0, 1.0]])
    assert mean_cross_entropy(probabilities, np.array([0])) == np.inf


def test_two_equal_logits_have_loss_ln_2():
    # softmax([0, 0]) puts probability 1/2 on the true class.
    logits = np.array([[0.0, 0.0], [2.0, 2.0]])
    labels = np.array([0, 1])
    assert mean_cross_entropy_from_logits(logits, labels) == pytest.approx(np.log(2.0))


def test_logits_loss_matches_the_probability_definition_without_overflow():
    logits = np.array([[1000.0, 1000.0, 1003.0]])
    labels = np.array([2])
    from_logits = mean_cross_entropy_from_logits(logits, labels)
    assert np.isfinite(from_logits)
    # The loss depends on differences. Subtracting 1000 leaves [0, 0, 3].
    stable = mean_cross_entropy_from_logits(np.array([[0.0, 0.0, 3.0]]), labels)
    assert from_logits == pytest.approx(stable)


def test_softmax_cross_entropy_gradient_for_two_equal_logits():
    # p = [1/2, 1/2], true class 0, one example.
    # ∂L/∂z = p − one_hot = [-1/2, 1/2].
    logits = np.array([[0.0, 0.0]])
    gradient = softmax_cross_entropy_backward(logits, np.array([0]))
    assert gradient == pytest.approx(np.array([[-0.5, 0.5]]))


def test_mean_loss_divides_the_softmax_gradient_by_the_batch_size():
    logits = np.array([[0.0, 0.0], [0.0, 0.0]])
    gradient = softmax_cross_entropy_backward(logits, np.array([0, 1]))
    assert gradient == pytest.approx(np.array([[-0.25, 0.25], [0.25, -0.25]]))


def test_softmax_cross_entropy_gradient_matches_central_differences():
    logits = np.array([[0.2, -0.4, 1.0], [0.0, 0.5, -0.2]])
    labels = np.array([2, 0])
    analytical = softmax_cross_entropy_backward(logits, labels)
    numerical = np.empty_like(logits)
    step = 1e-6
    for index in np.ndindex(logits.shape):
        plus = logits.copy()
        minus = logits.copy()
        plus[index] += step
        minus[index] -= step
        high = mean_cross_entropy_from_logits(plus, labels)
        low = mean_cross_entropy_from_logits(minus, labels)
        numerical[index] = (high - low) / (2.0 * step)
    assert analytical == pytest.approx(numerical, rel=1e-5, abs=1e-6)
