"""Mean cross-entropy, the number training will try to make small.

The definition is the negative log probability of the true class, averaged
over the batch. The logits form computes that log with a log-sum-exp, which
remains finite for large scores. The backward of softmax followed by this
loss is one local chain-rule factor: predicted probability minus a 1 on the
true class, divided by the batch size.
"""

from __future__ import annotations

import numpy as np

from nef.nn.activations import softmax

Array = np.ndarray


def mean_cross_entropy(probabilities: Array, labels: Array) -> float:
    """Return the mean of −log p(true class).

    Parameters
    ----------
    probabilities : (batch, classes)
        Each row is a distribution. Only the true-class entry is used.
    labels : (batch,)
        Integer class ids.

    This is the definition. A true-class probability of 0 makes the loss
    infinite. Training uses :func:`mean_cross_entropy_from_logits`, which
    stays finite for large scores.
    """
    probabilities = _as_probability_matrix(probabilities)
    class_ids = _as_class_ids(labels, probabilities.shape[0], probabilities.shape[1])
    chosen = probabilities[np.arange(probabilities.shape[0]), class_ids]
    with np.errstate(divide="ignore"):
        # A true-class probability of 0 is an infinite loss, which is the
        # definition of -log(0), not a signal failure.
        return float(np.mean(-np.log(chosen)))


def mean_cross_entropy_from_logits(logits: Array, labels: Array) -> float:
    """Return the mean cross-entropy directly from logits.

    For one example, −log softmax(z) at the true class equals

        log(sum_j exp(z_j)) − z_true.

    The max logit is subtracted inside the sum and added back, so a large
    score cannot overflow the exponential.
    """
    scores = _as_logit_matrix(logits)
    class_ids = _as_class_ids(labels, scores.shape[0], scores.shape[1])
    row_max = np.max(scores, axis=1)
    shifted = scores - row_max[:, None]
    log_sum_exp = row_max + np.log(np.sum(np.exp(shifted), axis=1))
    chosen = scores[np.arange(scores.shape[0]), class_ids]
    return float(np.mean(log_sum_exp - chosen))


def softmax_cross_entropy_backward(logits: Array, labels: Array) -> Array:
    """Return ∂L/∂logits for the mean cross-entropy of a softmax.

    Parameters
    ----------
    logits : (batch, classes)
        Final-layer pre-activations.
    labels : (batch,)
        Integer class ids.

    Returns
    -------
    (batch, classes)
        For a mean over the batch, each row is ``(softmax(logits) − one_hot) / batch``.
        The batch division is required because L averages the per-example losses.
    """
    scores = _as_logit_matrix(logits)
    class_ids = _as_class_ids(labels, scores.shape[0], scores.shape[1])
    grad = softmax(scores)
    grad[np.arange(scores.shape[0]), class_ids] -= 1.0
    grad /= scores.shape[0]
    return grad


def _as_probability_matrix(probabilities: Array) -> Array:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(
            "probabilities must have shape (batch, classes), "
            f"got {values.shape}"
        )
    return values


def _as_logit_matrix(logits: Array) -> Array:
    scores = np.asarray(logits, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError(f"logits must have shape (batch, classes), got {scores.shape}")
    if scores.shape[0] == 0 or scores.shape[1] == 0:
        raise ValueError(f"logits must be non-empty, got {scores.shape}")
    return scores


def _as_class_ids(labels: Array, batch: int, n_classes: int) -> Array:
    class_ids = np.asarray(labels)
    if class_ids.shape != (batch,):
        raise ValueError(f"labels must have shape ({batch},), got {class_ids.shape}")
    if not np.issubdtype(class_ids.dtype, np.integer):
        raise ValueError(f"labels must be integers, got dtype {class_ids.dtype}")
    if np.any(class_ids < 0) or np.any(class_ids >= n_classes):
        raise ValueError(f"labels must be in [0, {n_classes}), got {class_ids}")
    return class_ids
