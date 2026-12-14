"""GPU protocol: probe, missing-CUDA note, energy math, float32 modules."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nef.bench.protocol import summarize_latencies
from nef.convert.grid import Configuration
from nef.convert.int8 import quantize_network
from nef.convert.low_rank import low_rank
from nef.gpu.device import MissingCuda, probe_device, require_cuda
from nef.gpu.measure import measure_gpu
from nef.gpu.nvml import (
    NvmlAccumulator,
    NvmlSample,
    energy_joules,
    energy_per_example_joules,
)
from nef.gpu.report import render_missing_cuda_report, render_report
from nef.gpu.torch_device import (
    module_from_parameters,
    predict_configuration_device,
    predict_device_int8_scaled,
)
from nef.nn.mlp import MLPParameters, forward, initialize_parameters


def test_probe_reports_whether_cuda_is_available():
    probe = probe_device()
    assert probe.torch_version is not None
    assert probe.cuda_available == torch.cuda.is_available()
    if not probe.cuda_available:
        assert probe.device_count == 0
        assert probe.device_name is None


def test_require_cuda_raises_when_unavailable(monkeypatch):
    from nef.gpu import device as device_module

    fake = device_module.DeviceProbe(
        cuda_available=False,
        device_count=0,
        device_name=None,
        torch_version="test",
        cuda_build=None,
        nvml_available=False,
        nvml_detail="forced missing",
    )
    monkeypatch.setattr(device_module, "probe_device", lambda: fake)
    with pytest.raises(MissingCuda, match="CUDA is not available"):
        require_cuda()


def test_missing_cuda_report_does_not_claim_timings():
    from nef.gpu.device import DeviceProbe

    probe = DeviceProbe(
        cuda_available=False,
        device_count=0,
        device_name=None,
        torch_version="2.x",
        cuda_build="12.x",
        nvml_available=False,
        nvml_detail="NVML library not present",
    )
    text = render_missing_cuda_report(probe, hardware="test host")
    assert "not invent" in text.lower() or "must not invent" in text.lower()
    assert "No configuration was timed" in text
    assert "`False`" in text or "false" in text.lower()


def test_energy_helpers_leave_none_when_power_is_missing():
    assert energy_joules(None, 1.0) is None
    assert energy_per_example_joules(None, 1.0, 64) is None
    assert energy_joules(100.0, 0.5) == pytest.approx(50.0)
    assert energy_per_example_joules(100.0, 0.5, 50) == pytest.approx(1.0)


def test_nvml_accumulator_means():
    acc = NvmlAccumulator([], [], [])
    assert acc.mean_utilization() is None
    assert acc.mean_power_watts() is None
    acc.record(NvmlSample(40.0, 50.0, 1024))
    acc.record(NvmlSample(60.0, 70.0, 2048))
    assert acc.mean_utilization() == pytest.approx(50.0)
    assert acc.max_utilization() == pytest.approx(60.0)
    assert acc.mean_power_watts() == pytest.approx(60.0)
    assert acc.peak_memory_used_bytes() == 2048


def test_latency_summary_matches_protocol():
    times = [0.002, 0.004, 0.006, 0.008]
    median, tail, throughput = summarize_latencies(times, batch_size=64)
    assert median == pytest.approx(0.005)
    assert throughput == pytest.approx((4 * 64) / sum(times))


def test_float32_module_keeps_identity_between_low_rank_factors():
    params = MLPParameters(
        (np.array([[1.0, 2.0], [2.0, 4.0]], dtype=np.float64),),
        (np.array([0.5, -0.25], dtype=np.float64),),
    )
    factored = low_rank(params, fraction=0.5)
    module = module_from_parameters(factored, device=torch.device("cpu"), dtype=torch.float32)
    assert module.activations == ("identity", "identity")
    inputs = np.array([[1.0, -1.0], [0.5, 0.25]], dtype=np.float64)
    with torch.no_grad():
        logits = module(
            torch.from_numpy(inputs).to(dtype=torch.float32)
        ).numpy()
    expected = forward(inputs, factored).logits.astype(np.float32)
    assert logits == pytest.approx(expected, abs=1e-5)


def test_scaled_int8_device_path_matches_numpy_on_cpu():
    from nef.convert.int8 import forward_int8

    params = MLPParameters(
        (np.array([[1.0, -0.5], [0.25, 0.75]], dtype=np.float64),),
        (np.array([0.1, -0.2], dtype=np.float64),),
    )
    network = quantize_network(params)
    inputs = np.array([[1.0, 2.0], [-1.0, 0.5]], dtype=np.float64)
    numpy_probabilities = forward_int8(inputs, network, path="scaled").probabilities
    torch_probabilities = predict_device_int8_scaled(
        network, device=torch.device("cpu"), dtype=torch.float64
    )(inputs)
    assert torch_probabilities == pytest.approx(numpy_probabilities, abs=1e-12)


def test_measure_gpu_rejects_a_cpu_device():
    params = initialize_parameters((4, 3, 2), seed=0)
    config = Configuration("tiny", params)
    images = np.random.default_rng(0).random((8, 4))
    labels = np.zeros(8, dtype=np.int64)
    baseline = predict_configuration_device(config, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="cuda"):
        measure_gpu(
            config,
            images,
            labels,
            baseline,
            device=torch.device("cpu"),
            batch_size=4,
            warmup=0,
            repeats=1,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_measure_gpu_on_a_tiny_net_when_cuda_exists():
    params = initialize_parameters((4, 3, 2), seed=2)
    config = Configuration("tiny", params)
    rng = np.random.default_rng(3)
    images = rng.random((16, 4))
    labels = rng.integers(0, 2, size=16)
    baseline = predict_configuration_device(config, device=torch.device("cuda:0"))
    row = measure_gpu(
        config,
        images,
        labels,
        baseline,
        device=torch.device("cuda:0"),
        batch_size=4,
        warmup=1,
        repeats=3,
    )
    assert row.throughput_per_s > 0
    assert row.peak_allocated_bytes > 0
    assert row.latency_p50_s > 0


def test_render_report_marks_missing_energy():
    from nef.gpu.device import DeviceProbe
    from nef.gpu.measure import GpuMeasurement

    probe = DeviceProbe(
        cuda_available=True,
        device_count=1,
        device_name="Fake GPU",
        torch_version="2.x",
        cuda_build="12.x",
        nvml_available=False,
        nvml_detail="NVML library not present",
    )
    row = GpuMeasurement(
        name="baseline",
        accuracy=0.8827,
        agreement=1.0,
        loss=0.3,
        parameters=100,
        stored_bytes=800,
        flops=218368,
        activation_bytes=1000,
        latency_p50_s=0.001,
        latency_p95_s=0.002,
        throughput_per_s=64000.0,
        batch_size=64,
        repeats=100,
        device_name="Fake GPU",
        dtype="float32",
        peak_allocated_bytes=2_000_000,
        host_to_device_s=0.0001,
        utilization_mean_percent=None,
        utilization_max_percent=None,
        energy_per_example_j=None,
        mean_power_w=None,
        nvml_present=False,
    )
    text = render_report(
        [row],
        baseline_accuracy=0.8827,
        floor=0.99,
        hardware="test",
        batch_size=64,
        warmup=20,
        repeats=100,
        probe=probe,
    )
    assert "Energy per inference was not claimed" in text
    assert "**baseline**" in text
