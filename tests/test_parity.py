"""PyTorch agrees with the NumPy network on the same weights and the same batches."""

import numpy as np
import pytest

from nef.nn.mlp import initialize_parameters
from nef.parity import (
    adam_parameters_after_shared_steps,
    max_gradient_difference,
    numpy_and_torch_logits,
)
from nef.train import minibatch_indices


def test_minibatch_order_is_fixed_by_the_seed():
    first = minibatch_indices(100, 30, np.random.default_rng(0))
    second = minibatch_indices(100, 30, np.random.default_rng(0))
    assert len(first) == 4
    assert first[-1].size == 10
    for left, right in zip(first, second, strict=True):
        assert left.tolist() == right.tolist()


def test_pytorch_logits_match_numpy_on_a_shared_batch():
    rng = np.random.default_rng(0)
    params = initialize_parameters((6, 5, 4), seed=1)
    inputs = rng.normal(size=(7, 6))
    numpy_logits, torch_logits = numpy_and_torch_logits(params, inputs)
    assert torch_logits == pytest.approx(numpy_logits, abs=1e-8)


def test_pytorch_gradients_match_numpy_on_every_parameter():
    rng = np.random.default_rng(2)
    params = initialize_parameters((6, 5, 3), seed=3)
    inputs = rng.normal(size=(8, 6))
    labels = rng.integers(0, 3, size=8)
    assert max_gradient_difference(params, inputs, labels) < 1e-8


def test_adam_steps_stay_aligned_for_several_shared_batches():
    rng = np.random.default_rng(4)
    params = initialize_parameters((5, 4, 3), seed=5)
    batches = tuple(
        (rng.normal(size=(6, 5)), rng.integers(0, 3, size=6)) for _step in range(4)
    )
    numpy_params, torch_params = adam_parameters_after_shared_steps(
        params, batches, learning_rate=1e-2
    )
    for numpy_weight, torch_weight in zip(numpy_params.weights, torch_params.weights, strict=True):
        assert torch_weight == pytest.approx(numpy_weight, abs=1e-8)
    for numpy_bias, torch_bias in zip(numpy_params.biases, torch_params.biases, strict=True):
        assert torch_bias == pytest.approx(numpy_bias, abs=1e-8)
