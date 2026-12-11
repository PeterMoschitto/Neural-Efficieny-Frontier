"""Parameter updates.

SGD subtracts a fixed fraction of the gradient. Adam keeps a running average
of the gradient and of its square, then steps along the bias-corrected
averages. Both return a new :class:`~nef.nn.mlp.MLPParameters`. The previous
parameters are left unchanged, which is what makes a checkpoint a real copy.
"""

from __future__ import annotations

import numpy as np

from nef.nn.backward import ParameterGradients
from nef.nn.mlp import MLPParameters

Array = np.ndarray


class SGD:
    """Minibatch gradient descent with a constant learning rate."""

    def __init__(self, learning_rate: float) -> None:
        if learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate}")
        self.learning_rate = float(learning_rate)

    def step(self, params: MLPParameters, grads: ParameterGradients) -> MLPParameters:
        """Return W − lr · ∂L/∂W and b − lr · ∂L/∂b for every layer."""
        _check_shapes(params, grads)
        weights = tuple(
            weight - self.learning_rate * grad
            for weight, grad in zip(params.weights, grads.weights)
        )
        biases = tuple(
            bias - self.learning_rate * grad
            for bias, grad in zip(params.biases, grads.biases)
        )
        return MLPParameters(weights, biases)


class Adam:
    """Adam with bias-corrected first and second moments.

    The moments start at zero and stay inside this optimizer. A checkpoint of
    the network does not contain them: the saved baseline is a frozen set of
    weights, not a paused training run.

    At step t, with gradient g,

        m = β1 m + (1 − β1) g
        v = β2 v + (1 − β2) g²
        m̂ = m / (1 − β1^t)
        v̂ = v / (1 − β2^t)
        θ = θ − lr · m̂ / (√v̂ + ε)
    """

    def __init__(
        self,
        learning_rate: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        if learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate}")
        if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError(f"betas must lie in [0, 1), got {beta1} and {beta2}")
        if epsilon <= 0.0:
            raise ValueError(f"epsilon must be positive, got {epsilon}")
        self.learning_rate = float(learning_rate)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
        self.step_count = 0
        self._moment_w: list[Array] | None = None
        self._moment_b: list[Array] | None = None
        self._variance_w: list[Array] | None = None
        self._variance_b: list[Array] | None = None

    def step(self, params: MLPParameters, grads: ParameterGradients) -> MLPParameters:
        """Return the Adam update and remember the new moments."""
        _check_shapes(params, grads)
        self._ensure_state(params)
        assert self._moment_w is not None
        assert self._moment_b is not None
        assert self._variance_w is not None
        assert self._variance_b is not None
        self.step_count += 1
        correction1 = 1.0 - self.beta1**self.step_count
        correction2 = 1.0 - self.beta2**self.step_count
        weights: list[Array] = []
        biases: list[Array] = []
        for index, (weight, grad) in enumerate(zip(params.weights, grads.weights)):
            moment = self.beta1 * self._moment_w[index] + (1.0 - self.beta1) * grad
            variance = self.beta2 * self._variance_w[index] + (1.0 - self.beta2) * grad * grad
            self._moment_w[index] = moment
            self._variance_w[index] = variance
            weights.append(
                weight
                - self.learning_rate
                * (moment / correction1)
                / (np.sqrt(variance / correction2) + self.epsilon)
            )
        for index, (bias, grad) in enumerate(zip(params.biases, grads.biases)):
            moment = self.beta1 * self._moment_b[index] + (1.0 - self.beta1) * grad
            variance = self.beta2 * self._variance_b[index] + (1.0 - self.beta2) * grad * grad
            self._moment_b[index] = moment
            self._variance_b[index] = variance
            biases.append(
                bias
                - self.learning_rate
                * (moment / correction1)
                / (np.sqrt(variance / correction2) + self.epsilon)
            )
        return MLPParameters(tuple(weights), tuple(biases))

    def _ensure_state(self, params: MLPParameters) -> None:
        if self._moment_w is None:
            self._moment_w = [np.zeros_like(weight) for weight in params.weights]
            self._moment_b = [np.zeros_like(bias) for bias in params.biases]
            self._variance_w = [np.zeros_like(weight) for weight in params.weights]
            self._variance_b = [np.zeros_like(bias) for bias in params.biases]
            return
        for index, (weight, moment) in enumerate(zip(params.weights, self._moment_w)):
            if weight.shape != moment.shape:
                raise ValueError(
                    f"layer {index} weight shape changed from {moment.shape} to {weight.shape}"
                )


def _check_shapes(params: MLPParameters, grads: ParameterGradients) -> None:
    if len(grads.weights) != len(params.weights) or len(grads.biases) != len(params.biases):
        raise ValueError(
            "gradient layer count does not match the network: "
            f"{len(grads.weights)} weight gradients, {len(params.weights)} weight matrices"
        )
    for index, (weight, grad) in enumerate(zip(params.weights, grads.weights)):
        if weight.shape != grad.shape:
            raise ValueError(
                f"layer {index} weight gradient has shape {grad.shape}, expected {weight.shape}"
            )
    for index, (bias, grad) in enumerate(zip(params.biases, grads.biases)):
        if bias.shape != grad.shape:
            raise ValueError(
                f"layer {index} bias gradient has shape {grad.shape}, expected {bias.shape}"
            )
