"""Time the version-1 grid under NumPy and under PyTorch in one process."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch

from nef.bench.protocol import (
    Measurement,
    Predict,
    agreement_of,
    blas_thread_description,
    loss_and_accuracy_of,
    one_blas_thread,
    predict_configuration,
    retained_activation_bytes,
    stored_byte_count,
    summarize_latencies,
)
from nef.convert.grid import Configuration
from nef.nn.mlp import count_parameters, dominant_flops
from nef.runtime.torch_forward import predict_configuration_torch

Array = np.ndarray

ACCURACY_MATCH = 1e-12


class AccuracyMismatch(RuntimeError):
    """NumPy and PyTorch disagreed on test accuracy for one configuration."""


@dataclass(frozen=True)
class DualMeasurement:
    """One configuration timed under both runtimes."""

    name: str
    parameters: int
    stored_bytes: int
    flops: int
    activation_bytes: int
    numpy: Measurement
    torch: Measurement


def measure_dual(
    config: Configuration,
    test_images: Array,
    test_labels: Array,
    baseline: Predict,
    batch_size: int = 64,
    warmup: int = 20,
    repeats: int = 100,
) -> DualMeasurement:
    """Score and time one configuration under NumPy, then under PyTorch."""
    numpy_predict = predict_configuration(config)
    torch_predict = predict_configuration_torch(config)
    numpy_loss, numpy_accuracy = loss_and_accuracy_of(numpy_predict, test_images, test_labels)
    torch_loss, torch_accuracy = loss_and_accuracy_of(torch_predict, test_images, test_labels)
    if abs(numpy_accuracy - torch_accuracy) > ACCURACY_MATCH:
        raise AccuracyMismatch(
            f"{config.name}: NumPy accuracy {numpy_accuracy:.12f} and "
            f"PyTorch accuracy {torch_accuracy:.12f} differ by more than {ACCURACY_MATCH}"
        )
    numpy_agreement = agreement_of(numpy_predict, baseline, test_images)
    torch_agreement = agreement_of(torch_predict, baseline, test_images)
    timed = np.ascontiguousarray(test_images[:batch_size])
    numpy_timing = _time_predict(numpy_predict, timed, batch_size, warmup, repeats, runtime="numpy")
    torch_timing = _time_predict(torch_predict, timed, batch_size, warmup, repeats, runtime="torch")
    shared = dict(
        parameters=count_parameters(config.params),
        stored_bytes=stored_byte_count(config),
        flops=dominant_flops(config.params),
        activation_bytes=retained_activation_bytes(config.params, batch_size),
        batch_size=batch_size,
        repeats=repeats,
    )
    numpy_row = Measurement(
        name=config.name,
        accuracy=numpy_accuracy,
        agreement=numpy_agreement,
        loss=numpy_loss,
        latency_p50_s=numpy_timing[0],
        latency_p95_s=numpy_timing[1],
        throughput_per_s=numpy_timing[2],
        blas_threads=numpy_timing[3],
        **shared,
    )
    torch_row = Measurement(
        name=config.name,
        accuracy=torch_accuracy,
        agreement=torch_agreement,
        loss=torch_loss,
        latency_p50_s=torch_timing[0],
        latency_p95_s=torch_timing[1],
        throughput_per_s=torch_timing[2],
        blas_threads=torch_timing[3],
        **shared,
    )
    return DualMeasurement(
        name=config.name,
        parameters=shared["parameters"],
        stored_bytes=shared["stored_bytes"],
        flops=shared["flops"],
        activation_bytes=shared["activation_bytes"],
        numpy=numpy_row,
        torch=torch_row,
    )


def _time_predict(
    predict: Predict,
    timed: Array,
    batch_size: int,
    warmup: int,
    repeats: int,
    runtime: str,
) -> tuple[float, float, float, str]:
    with _runtime_threads(runtime):
        for _iteration in range(warmup):
            predict(timed)
        times = []
        for _iteration in range(repeats):
            started = time.perf_counter()
            predict(timed)
            times.append(time.perf_counter() - started)
        threads = _thread_description(runtime)
    median, tail, throughput = summarize_latencies(times, batch_size)
    return median, tail, throughput, threads


@contextmanager
def _runtime_threads(runtime: str):
    if runtime == "numpy":
        with one_blas_thread():
            yield
        return
    if runtime != "torch":
        raise ValueError(f"runtime must be numpy or torch, got {runtime}")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _thread_description(runtime: str) -> str:
    if runtime == "numpy":
        return blas_thread_description()
    return f"torch threads={torch.get_num_threads()}"
