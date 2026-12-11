"""Low-rank factors reconstruct the kept singular components and stay differentiable."""

import numpy as np
import pytest

from nef.convert.low_rank import low_rank
from nef.nn.backward import backward
from nef.nn.loss import mean_cross_entropy_from_logits
from nef.nn.mlp import MLPParameters, dominant_flops, forward, initialize_parameters


def test_a_rank_one_matrix_is_reconstructed_by_the_two_factors():
    weight = np.array([[1.0, 2.0], [2.0, 4.0]])
    bias = np.array([0.5, -0.25])
    params = MLPParameters((weight,), (bias,))
    factored = low_rank(params, fraction=0.5)
    assert [item.shape for item in factored.weights] == [(1, 2), (2, 1)]
    assert factored.activations == ("identity", "identity")
    assert factored.biases[0] == pytest.approx(0.0)
    assert factored.biases[1] == pytest.approx(bias)
    reconstructed = factored.weights[1] @ factored.weights[0]
    assert reconstructed == pytest.approx(weight, abs=1e-8)
    inputs = np.array([[1.0, -1.0], [0.5, 0.25]])
    dense = forward(inputs, params).logits
    thin = forward(inputs, factored).logits
    assert thin == pytest.approx(dense, abs=1e-8)


def test_factoring_drops_the_matmul_flop_count_when_the_rank_shrinks():
    weight = np.arange(24, dtype=np.float64).reshape(4, 6)
    params = MLPParameters((weight,), (np.zeros(4),))
    factored = low_rank(params, fraction=0.5)
    assert dominant_flops(factored) < dominant_flops(params)


def test_a_non_positive_fraction_is_rejected():
    params = MLPParameters((np.eye(2),), (np.zeros(2),))
    with pytest.raises(ValueError, match="fraction"):
        low_rank(params, fraction=0.0)


def test_full_fraction_leaves_the_layer_dense():
    params = MLPParameters((np.eye(3),), (np.zeros(3),))
    assert len(low_rank(params, fraction=1.0).weights) == 1


def test_factored_network_gradients_match_central_differences():
    rng = np.random.default_rng(0)
    inputs = rng.normal(size=(5, 4))
    labels = rng.integers(0, 2, size=5)
    factored = low_rank(initialize_parameters((4, 3, 2), seed=1), fraction=0.5)

    def loss_of(candidate: MLPParameters) -> float:
        return mean_cross_entropy_from_logits(forward(inputs, candidate).logits, labels)

    _loss, grads = backward(inputs, labels, factored)
    for layer, weight_grad in enumerate(grads.weights):
        assert weight_grad == pytest.approx(
            _numeric_gradient(loss_of, factored, layer, "weight"), rel=1e-4, abs=1e-5
        )
        assert grads.biases[layer] == pytest.approx(
            _numeric_gradient(loss_of, factored, layer, "bias"), rel=1e-4, abs=1e-5
        )


def _numeric_gradient(loss_of, params: MLPParameters, layer: int, kind: str, step: float = 1e-5):
    source = params.weights if kind == "weight" else params.biases
    gradient = np.empty_like(source[layer])
    for index in np.ndindex(gradient.shape):
        plus = [array.copy() for array in source]
        minus = [array.copy() for array in source]
        plus[layer][index] += step
        minus[layer][index] -= step
        if kind == "weight":
            high = loss_of(MLPParameters(tuple(plus), params.biases, params.activations))
            low = loss_of(MLPParameters(tuple(minus), params.biases, params.activations))
        else:
            high = loss_of(MLPParameters(params.weights, tuple(plus), params.activations))
            low = loss_of(MLPParameters(params.weights, tuple(minus), params.activations))
        gradient[index] = (high - low) / (2.0 * step)
    return gradient
