"""A short Adam fine-tune after a conversion that removed capacity.

The step count is a cap, not a search. The same cap is used for every
converted network so the comparison is the conversion, not a longer training
budget. The original baseline object is never passed to the optimizer; the
caller passes the converted copy.
"""

from __future__ import annotations

import numpy as np

from nef.nn.backward import backward
from nef.nn.mlp import MLPParameters
from nef.nn.optim import Adam
from nef.train import minibatch_indices

Array = np.ndarray

RECOVERY_STEPS = 400
RECOVERY_LEARNING_RATE = 1e-3
RECOVERY_BATCH_SIZE = 128
RECOVERY_SEED = 0


def recover(
    params: MLPParameters,
    images: Array,
    labels: Array,
    steps: int = RECOVERY_STEPS,
    learning_rate: float = RECOVERY_LEARNING_RATE,
    batch_size: int = RECOVERY_BATCH_SIZE,
    seed: int = RECOVERY_SEED,
) -> MLPParameters:
    """Return fine-tuned parameters after exactly ``steps`` Adam updates."""
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    if images.shape[0] != labels.shape[0]:
        raise ValueError(
            f"images and labels disagree: {images.shape[0]} versus {labels.shape[0]}"
        )
    optimizer = Adam(learning_rate=learning_rate)
    rng = np.random.default_rng(seed)
    taken = 0
    while taken < steps:
        for batch in minibatch_indices(images.shape[0], batch_size, rng):
            _loss, grads = backward(images[batch], labels[batch], params)
            params = optimizer.step(params, grads)
            taken += 1
            if taken >= steps:
                break
    return params
