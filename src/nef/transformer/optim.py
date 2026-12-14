"""Adam over an ordered list of arrays (transformer parameters)."""

from __future__ import annotations

import numpy as np

Array = np.ndarray


class ListAdam:
    """Adam that steps parallel lists of parameter and gradient arrays."""

    def __init__(
        self,
        learning_rate: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        if learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate}")
        self.learning_rate = float(learning_rate)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
        self.step_count = 0
        self._m: list[Array] | None = None
        self._v: list[Array] | None = None

    def step(self, params: list[Array], grads: list[Array]) -> list[Array]:
        if len(params) != len(grads):
            raise ValueError(f"got {len(params)} params and {len(grads)} grads")
        if self._m is None:
            self._m = [np.zeros_like(p) for p in params]
            self._v = [np.zeros_like(p) for p in params]
        assert self._v is not None
        self.step_count += 1
        t = self.step_count
        updated: list[Array] = []
        for index, (param, grad) in enumerate(zip(params, grads)):
            self._m[index] = self.beta1 * self._m[index] + (1.0 - self.beta1) * grad
            self._v[index] = self.beta2 * self._v[index] + (1.0 - self.beta2) * (grad * grad)
            m_hat = self._m[index] / (1.0 - self.beta1**t)
            v_hat = self._v[index] / (1.0 - self.beta2**t)
            updated.append(param - self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon))
        return updated
