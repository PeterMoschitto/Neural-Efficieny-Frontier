"""Module 1.1: one neuron's pre-activation and ReLU output."""

import numpy as np
import pytest

from nef.nn.neuron import pre_activation, relu


def test_pre_activation_matches_hand_computation():
    # z = 0.5*1 + (-1)*2 + 0.25*3 + 0.1 = -0.65
    x = np.array([1.0, 2.0, 3.0])
    w = np.array([0.5, -1.0, 0.25])
    assert pre_activation(x, w, b=0.1) == pytest.approx(-0.65)


def test_relu_is_the_output_not_the_pre_activation():
    z = pre_activation(
        np.array([1.0, 2.0, 3.0]),
        np.array([0.5, -1.0, 0.25]),
        b=0.1,
    )
    assert z == pytest.approx(-0.65)
    assert relu(z) == pytest.approx(0.0)
    assert relu(1.5) == pytest.approx(1.5)
    assert relu(0.0) == pytest.approx(0.0)


def test_pre_activation_rejects_a_batch():
    batch = np.ones((4, 3))
    weights = np.ones(3)
    with pytest.raises(ValueError, match="ndim 1"):
        pre_activation(batch, weights, b=0.0)


def test_pre_activation_rejects_different_lengths():
    with pytest.raises(ValueError, match="same shape"):
        pre_activation(np.ones(3), np.ones(2), b=0.0)
