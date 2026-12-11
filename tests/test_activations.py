"""Module 1.4: ReLU on a layer, and a softmax that survives large logits."""

import numpy as np
import pytest

from nef.nn.activations import relu, relu_grad, softmax


def test_relu_zeros_negative_entries_and_keeps_positive_ones():
    pre_activations = np.array([[-1.0, 0.0, 2.5]])
    assert relu(pre_activations) == pytest.approx(np.array([[0.0, 0.0, 2.5]]))


def test_relu_of_a_scalar_stays_a_float():
    assert relu(-0.65) == pytest.approx(0.0)
    assert isinstance(relu(-0.65), float)


def test_relu_gradient_is_one_only_for_positive_pre_activations():
    pre_activations = np.array([[-0.2, 0.0, 4.0]])
    assert relu_grad(pre_activations) == pytest.approx(np.array([[0.0, 0.0, 1.0]]))


def test_softmax_matches_a_hand_calculation():
    # Subtract the max, 3. exp([1, 2, 3] - 3) = [exp(-2), exp(-1), 1].
    logits = np.array([[1.0, 2.0, 3.0]])
    probabilities = softmax(logits)
    expected = np.exp(np.array([-2.0, -1.0, 0.0]))
    expected = expected / expected.sum()
    assert probabilities.shape == (1, 3)
    assert probabilities[0] == pytest.approx(expected)
    assert probabilities.sum() == pytest.approx(1.0)


def test_softmax_of_huge_equal_logits_is_uniform_and_finite():
    probabilities = softmax(np.full((2, 4), 1000.0))
    assert np.isfinite(probabilities).all()
    assert probabilities == pytest.approx(np.full((2, 4), 0.25))


def test_softmax_rejects_a_bare_vector():
    with pytest.raises(ValueError, match="batch, classes"):
        softmax(np.array([1.0, 2.0, 3.0]))
