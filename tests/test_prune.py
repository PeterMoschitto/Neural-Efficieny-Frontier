"""Structured pruning deletes the units with the smallest outgoing weights."""

import numpy as np
import pytest

from nef.convert.prune import structured_prune
from nef.nn.mlp import MLPParameters, count_parameters, dominant_flops, forward


def test_prune_keeps_the_unit_with_the_largest_outgoing_weight():
    # Three hidden units. Outgoing weights are 0.1, 5.0, -0.2.
    # Removing one third drops the first unit and shrinks both matrices.
    params = MLPParameters(
        weights=(
            np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            np.array([[0.1, 5.0, -0.2]]),
        ),
        biases=(np.array([0.0, 0.25, -0.5]), np.zeros(1)),
    )
    original = params.weights[0].copy()
    pruned = structured_prune(params, fraction=1 / 3)
    assert pruned.weights[0].shape == (2, 2)
    assert pruned.weights[1].shape == (1, 2)
    assert pruned.biases[0].tolist() == pytest.approx([0.25, -0.5])
    assert pruned.weights[1][0].tolist() == pytest.approx([5.0, -0.2])
    assert count_parameters(pruned) < count_parameters(params)
    assert dominant_flops(pruned) < dominant_flops(params)
    assert params.weights[0] == pytest.approx(original)
    result = forward(np.array([[1.0, -1.0]]), pruned)
    assert result.logits.shape == (1, 1)
    assert np.isfinite(result.probabilities).all()


def test_prune_fraction_outside_the_unit_interval_is_rejected():
    params = MLPParameters((np.ones((2, 2)),), (np.zeros(2),))
    with pytest.raises(ValueError, match="fraction"):
        structured_prune(params, fraction=1.0)
