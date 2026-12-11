"""One measurement protocol for every configuration, including the baseline.

Accuracy and agreement use the full test set. Latency uses one fixed batch,
after discarded warmup iterations, with BLAS limited to one thread when
threadpoolctl can do that. Throughput is examples per second over those timed
iterations only. FLOPs and activation bytes are counts from the shapes, not
readings from the process.
"""

from __future__ import annotations

import os
import platform
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np

from nef.convert.int8 import forward_int8, stored_bytes
from nef.convert.grid import Configuration
from nef.nn.loss import mean_cross_entropy
from nef.nn.mlp import MLPParameters, count_parameters, dominant_flops, forward, parameter_bytes

Array = np.ndarray
Predict = Callable[[Array], Array]


@dataclass(frozen=True)
class Measurement:
    """One configuration under the shared protocol."""

    name: str
    accuracy: float
    agreement: float
    loss: float
    parameters: int
    stored_bytes: int
    flops: int
    activation_bytes: int
    latency_p50_s: float
    latency_p95_s: float
    throughput_per_s: float
    batch_size: int
    repeats: int
    blas_threads: str


def predict_configuration(config: Configuration) -> Predict:
    """Return the probability function that both scoring and timing should call."""
    if config.forward_path == "scaled":
        if config.int8 is None:
            raise ValueError(f"{config.name} uses the scaled path and has no INT8 weights")
        network = config.int8

        def predict(x: Array, _network=network) -> Array:
            return forward_int8(x, _network, path="scaled").probabilities

        return predict

    params = config.params

    def predict(x: Array, _params=params) -> Array:
        return forward(x, _params).probabilities

    return predict


def stored_byte_count(config: Configuration) -> int:
    """Bytes of the form that is actually kept.

    INT8 rows count the int8 codes, the float scales, and the float biases.
    Every other row counts the float64 weights and biases.
    """
    if config.int8 is not None:
        return stored_bytes(config.int8)
    return parameter_bytes(config.params)


def retained_activation_bytes(params: MLPParameters, batch_size: int) -> int:
    """Bytes of the tensors one forward retains for this batch.

    That is the input, every pre-activation, and every hidden post-activation.
    It is an accounting estimate from the shapes. It is not the process RSS.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    total = batch_size * params.weights[0].shape[1]
    for index, weight in enumerate(params.weights):
        total += batch_size * weight.shape[0]
        if index < len(params.weights) - 1:
            total += batch_size * weight.shape[0]
    return total * 8


def summarize_latencies(times: list[float], batch_size: int) -> tuple[float, float, float]:
    """Return ``(median seconds, p95 seconds, examples per second)``.

    Throughput divides the timed examples by the sum of the timed iterations.
    Warmup iterations are not included in ``times``.
    """
    if not times:
        raise ValueError("latency summary needs at least one timed iteration")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    samples = np.asarray(times, dtype=np.float64)
    if np.any(samples < 0.0):
        raise ValueError("latencies must be non-negative")
    median = float(np.median(samples))
    tail = float(np.percentile(samples, 95))
    throughput = (len(times) * batch_size) / float(np.sum(samples))
    return median, tail, throughput


def measure(
    config: Configuration,
    test_images: Array,
    test_labels: Array,
    baseline: Predict,
    batch_size: int = 64,
    warmup: int = 20,
    repeats: int = 100,
) -> Measurement:
    """Score and time one configuration. The test labels are used only here."""
    if warmup < 0 or repeats <= 0:
        raise ValueError(f"warmup must be >= 0 and repeats > 0, got {warmup}, {repeats}")
    if test_images.shape[0] < batch_size:
        raise ValueError(
            f"the test set has {test_images.shape[0]} rows and the timed batch wants {batch_size}"
        )
    predict = predict_configuration(config)
    loss, accuracy = loss_and_accuracy_of(predict, test_images, test_labels)
    agreement = agreement_of(predict, baseline, test_images)
    timed = np.ascontiguousarray(test_images[:batch_size])
    with one_blas_thread():
        for _iteration in range(warmup):
            predict(timed)
        times = []
        for _iteration in range(repeats):
            started = time.perf_counter()
            predict(timed)
            times.append(time.perf_counter() - started)
        threads = blas_thread_description()
    median, tail, throughput = summarize_latencies(times, batch_size)
    return Measurement(
        name=config.name,
        accuracy=accuracy,
        agreement=agreement,
        loss=loss,
        parameters=count_parameters(config.params),
        stored_bytes=stored_byte_count(config),
        flops=dominant_flops(config.params),
        activation_bytes=retained_activation_bytes(config.params, batch_size),
        latency_p50_s=median,
        latency_p95_s=tail,
        throughput_per_s=throughput,
        batch_size=batch_size,
        repeats=repeats,
        blas_threads=threads,
    )


def machine_description() -> str:
    """The interpreter, library, and CPU the timings belong to.

    The BLAS thread count is not part of this string. It has to be read inside
    the limit that wraps the timed loop, and that count is stored on each
    :class:`Measurement`.
    """
    return (
        f"Python {platform.python_version()}, NumPy {np.__version__}, "
        f"{platform.machine()}, {os.cpu_count()} logical CPUs"
    )


def loss_and_accuracy_of(predict: Predict, images: Array, labels: Array) -> tuple[float, float]:
    """Mean cross-entropy and accuracy for every row, using an arbitrary predict function."""
    total_loss = 0.0
    correct = 0
    for start in range(0, images.shape[0], 512):
        stop = min(start + 512, images.shape[0])
        probabilities = predict(images[start:stop])
        batch_labels = labels[start:stop]
        total_loss += mean_cross_entropy(probabilities, batch_labels) * (stop - start)
        correct += int(np.sum(np.argmax(probabilities, axis=1) == batch_labels))
    count = images.shape[0]
    return total_loss / count, correct / count


def agreement_of(predict: Predict, baseline: Predict, images: Array) -> float:
    """Fraction of rows where ``predict`` and ``baseline`` choose the same class."""
    matched = 0
    for start in range(0, images.shape[0], 512):
        stop = min(start + 512, images.shape[0])
        left = np.argmax(predict(images[start:stop]), axis=1)
        right = np.argmax(baseline(images[start:stop]), axis=1)
        matched += int(np.sum(left == right))
    return matched / images.shape[0]


def one_blas_thread():
    """Limit threaded BLAS pools to one worker when threadpoolctl is installed."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return nullcontext()
    return threadpool_limits(limits=1)


def blas_thread_description() -> str:
    """Describe the BLAS thread pools visible to threadpoolctl."""
    try:
        from threadpoolctl import threadpool_info
    except ImportError:
        return "BLAS thread count unavailable"
    pools = threadpool_info()
    if not pools:
        return "no threaded BLAS reported"
    parts = [
        f"{pool.get('internal_api', pool.get('user_api', 'blas'))}={pool.get('num_threads')}"
        for pool in pools
    ]
    return "BLAS threads " + ", ".join(parts)
