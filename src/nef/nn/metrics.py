"""Loss and accuracy of a frozen network on a labeled batch.

Accuracy is the fraction of examples whose largest probability matches the
label. The loss is the mean cross-entropy, weighted by the number of examples
so a shorter final batch does not count as much as a full one.
"""

from __future__ import annotations

import numpy as np

from nef.nn.loss import mean_cross_entropy_from_logits
from nef.nn.mlp import MLPParameters, forward

Array = np.ndarray


def loss_and_accuracy(
    x: Array,
    labels: Array,
    params: MLPParameters,
    batch_size: int = 512,
) -> tuple[float, float]:
    """Return ``(mean cross-entropy, accuracy)`` for every row of ``x``."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    inputs = np.asarray(x, dtype=np.float64)
    class_ids = np.asarray(labels)
    if inputs.ndim != 2:
        raise ValueError(f"x must have shape (batch, features), got {inputs.shape}")
    if class_ids.shape != (inputs.shape[0],):
        raise ValueError(
            f"labels must have shape ({inputs.shape[0]},), got {class_ids.shape}"
        )
    if inputs.shape[0] == 0:
        raise ValueError("loss_and_accuracy expects at least one example")

    total_loss = 0.0
    correct = 0
    for start in range(0, inputs.shape[0], batch_size):
        stop = min(start + batch_size, inputs.shape[0])
        result = forward(inputs[start:stop], params)
        batch_labels = class_ids[start:stop]
        batch_loss = mean_cross_entropy_from_logits(result.logits, batch_labels)
        total_loss += batch_loss * (stop - start)
        correct += int(np.sum(np.argmax(result.probabilities, axis=1) == batch_labels))
    count = inputs.shape[0]
    return total_loss / count, correct / count
