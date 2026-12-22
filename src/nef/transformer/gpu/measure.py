"""Score and time one transformer configuration on a CUDA device."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from nef.bench.protocol import (
    Predict,
    agreement_of,
    loss_and_accuracy_of,
    summarize_latencies,
)
from nef.gpu.nvml import (
    NvmlAccumulator,
    energy_per_example_joules,
    nvml_session,
    sample_nvml,
)
from nef.transformer.convert import TransformerConfiguration
from nef.transformer.gpu.device_forward import build_resident_forward, predict_configuration_device
from nef.transformer.int8 import stored_bytes_int8
from nef.transformer.model import count_parameters, dominant_flops, parameter_bytes

Array = np.ndarray


@dataclass(frozen=True)
class TransformerGpuMeasurement:
    """One transformer configuration under the GPU protocol."""

    name: str
    accuracy: float
    agreement: float
    loss: float
    parameters: int
    stored_bytes: int
    flops: int
    latency_p50_s: float
    latency_p95_s: float
    throughput_per_s: float
    batch_size: int
    repeats: int
    device_name: str
    dtype: str
    peak_allocated_bytes: int
    host_to_device_s: float
    utilization_mean_percent: float | None
    utilization_max_percent: float | None
    energy_per_example_j: float | None
    mean_power_w: float | None
    nvml_present: bool


def measure_transformer_gpu(
    config: TransformerConfiguration,
    test_images: Array,
    test_labels: Array,
    baseline: Predict,
    *,
    device: torch.device | None = None,
    batch_size: int = 64,
    warmup: int = 20,
    repeats: int = 100,
    dtype: torch.dtype = torch.float32,
) -> TransformerGpuMeasurement:
    """Score the full test set on device and time a resident batch with CUDA events."""
    if warmup < 0 or repeats <= 0:
        raise ValueError(f"warmup must be >= 0 and repeats > 0, got {warmup}, {repeats}")
    if test_images.shape[0] < batch_size:
        raise ValueError(
            f"the test set has {test_images.shape[0]} rows and the timed batch wants {batch_size}"
        )
    if device is None:
        if not torch.cuda.is_available():
            raise RuntimeError("measure_transformer_gpu requires a CUDA device")
        device = torch.device("cuda:0")
    if device.type != "cuda":
        raise ValueError(f"transformer GPU protocol requires a cuda device, got {device}")

    predict = predict_configuration_device(config, device=device, dtype=dtype)
    loss, accuracy = loss_and_accuracy_of(predict, test_images, test_labels)
    agreement = agreement_of(predict, baseline, test_images)

    host_batch = np.ascontiguousarray(test_images[:batch_size], dtype=np.float64)
    transfer_started = time.perf_counter()
    device_batch = torch.from_numpy(host_batch).to(device=device, dtype=dtype)
    torch.cuda.synchronize(device)
    host_to_device_s = time.perf_counter() - transfer_started

    forward = build_resident_forward(config, device=device, dtype=dtype)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    with torch.no_grad():
        for _iteration in range(warmup):
            forward(device_batch)
        torch.cuda.synchronize(device)

        times_s: list[float] = []
        accumulator = NvmlAccumulator([], [], [])
        with nvml_session(device.index or 0) as handle:
            nvml_present = handle is not None
            for _iteration in range(repeats):
                if handle is not None:
                    accumulator.record(sample_nvml(handle))
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                forward(device_batch)
                end.record()
                torch.cuda.synchronize(device)
                times_s.append(start.elapsed_time(end) / 1000.0)
                if handle is not None:
                    accumulator.record(sample_nvml(handle))

    peak_allocated = int(torch.cuda.max_memory_allocated(device))
    median, tail, throughput = summarize_latencies(times_s, batch_size)
    duration = float(sum(times_s))
    mean_power = accumulator.mean_power_watts()
    energy = energy_per_example_joules(mean_power, duration, repeats * batch_size)

    if config.forward_path == "int8_scaled":
        if config.int8 is None:
            raise ValueError(f"{config.name} needs INT8 weights for stored-byte accounting")
        bytes_stored = stored_bytes_int8(config.int8)
    else:
        bytes_stored = parameter_bytes(config.params)

    return TransformerGpuMeasurement(
        name=config.name,
        accuracy=accuracy,
        agreement=agreement,
        loss=loss,
        parameters=count_parameters(config.params),
        stored_bytes=bytes_stored,
        flops=dominant_flops(config.params),
        latency_p50_s=median,
        latency_p95_s=tail,
        throughput_per_s=throughput,
        batch_size=batch_size,
        repeats=repeats,
        device_name=torch.cuda.get_device_name(device),
        dtype=str(dtype).replace("torch.", ""),
        peak_allocated_bytes=peak_allocated,
        host_to_device_s=host_to_device_s,
        utilization_mean_percent=accumulator.mean_utilization(),
        utilization_max_percent=accumulator.max_utilization(),
        energy_per_example_j=energy,
        mean_power_w=mean_power,
        nvml_present=nvml_present,
    )
