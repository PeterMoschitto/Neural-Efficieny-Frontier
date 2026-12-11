"""Recovery fine-tune updates the converted copy and leaves the baseline alone."""

import numpy as np
import pytest

from nef.convert.recover import recover
from nef.nn.metrics import loss_and_accuracy
from nef.nn.mlp import initialize_parameters


def test_recovery_rejects_zero_steps():
    params = initialize_parameters((3, 2), seed=0)
    images = np.zeros((4, 3))
    labels = np.zeros(4, dtype=np.int64)
    with pytest.raises(ValueError, match="steps"):
        recover(params, images, labels, steps=0)


def test_recovery_lowers_the_loss_without_editing_the_starting_weights():
    rng = np.random.default_rng(0)
    images = rng.normal(size=(24, 5))
    labels = rng.integers(0, 3, size=24)
    params = initialize_parameters((5, 8, 3), seed=1)
    before = params.weights[0].copy()
    initial_loss, _accuracy = loss_and_accuracy(images, labels, params, batch_size=24)
    tuned = recover(
        params,
        images,
        labels,
        steps=40,
        learning_rate=0.05,
        batch_size=24,
        seed=2,
    )
    final_loss, _accuracy = loss_and_accuracy(images, labels, tuned, batch_size=24)
    assert final_loss < initial_loss
    assert params.weights[0] == pytest.approx(before)
    assert not np.allclose(tuned.weights[0], before)
