"""Transformer GPU protocol: probe, missing-CUDA note, float32 device path."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nef.gpu.device import DeviceProbe, probe_device
from nef.transformer.convert import (
    TransformerConfiguration,
    low_rank_ffn,
    prune_heads,
)
from nef.transformer.ffn import assert_no_gelu_between_paired_factors
from nef.transformer.gpu.device_forward import (
    build_resident_forward,
    predict_configuration_device,
)
from nef.transformer.gpu.report import render_missing_cuda_report
from nef.transformer.int8 import predict_scaled, quantize_transformer
from nef.transformer.model import initialize_transformer, predict


def test_probe_reports_whether_cuda_is_available():
    probe = probe_device()
    assert probe.torch_version is not None
    assert probe.cuda_available == torch.cuda.is_available()
    if not probe.cuda_available:
        assert probe.device_count == 0
        assert probe.device_name is None


def test_missing_cuda_report_does_not_claim_timings():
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
    assert "must not invent" in text.lower()
    assert "No configuration was timed" in text
    assert "transformer" in text.lower()
    assert "`False`" in text or "false" in text.lower()


def test_float32_device_path_matches_numpy_on_cpu():
    params = initialize_transformer(seed=0)
    images = np.random.default_rng(1).random((4, 784))
    config = TransformerConfiguration("baseline", params)
    device_predict = predict_configuration_device(
        config, device=torch.device("cpu"), dtype=torch.float32
    )
    expected = predict(images, params).astype(np.float32)
    got = device_predict(images).astype(np.float32)
    assert got == pytest.approx(expected, abs=2e-4)


def test_factored_ffn_keeps_identity_between_factors_on_device():
    params = low_rank_ffn(initialize_transformer(seed=2), fraction=0.5)
    for block in params.blocks:
        assert_no_gelu_between_paired_factors(block.ffn)
        assert block.ffn.activations == ("identity", "gelu", "identity", "identity")
    config = TransformerConfiguration("ffn low-rank 0.5", params)
    forward = build_resident_forward(config, device=torch.device("cpu"), dtype=torch.float32)
    images = torch.randn(2, 784, dtype=torch.float32)
    with torch.no_grad():
        logits = forward(images)
    assert logits.shape == (2, 10)
    assert torch.isfinite(logits).all()


def test_head_pruned_device_path_runs_with_three_heads():
    params = prune_heads(initialize_transformer(seed=1), n_drop=1)
    assert params.blocks[0].w_qkv.shape[0] == 144
    config = TransformerConfiguration("head prune 1", params)
    forward = build_resident_forward(config, device=torch.device("cpu"), dtype=torch.float32)
    images = torch.randn(2, 784, dtype=torch.float32)
    with torch.no_grad():
        logits = forward(images)
    assert logits.shape == (2, 10)


def test_scaled_int8_device_path_matches_numpy_on_cpu():
    params = initialize_transformer(seed=3)
    network = quantize_transformer(params)
    config = TransformerConfiguration(
        "int8 scaled",
        params,
        forward_path="int8_scaled",
        int8=network,
    )
    images = np.random.default_rng(4).random((3, 784))
    device_predict = predict_configuration_device(
        config, device=torch.device("cpu"), dtype=torch.float32
    )
    expected = predict_scaled(images, network).astype(np.float32)
    got = device_predict(images).astype(np.float32)
    assert got == pytest.approx(expected, abs=2e-4)


def test_measure_rejects_cpu_device():
    from nef.transformer.gpu.measure import measure_transformer_gpu

    params = initialize_transformer(seed=5)
    config = TransformerConfiguration("baseline", params)
    images = np.zeros((8, 784), dtype=np.float64)
    labels = np.zeros(8, dtype=np.int64)

    def baseline(images_batch):
        return predict(images_batch, params)

    with pytest.raises(ValueError, match="cuda"):
        measure_transformer_gpu(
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
def test_cuda_tiny_net_times_one_batch():
    from nef.transformer.gpu.measure import measure_transformer_gpu

    params = initialize_transformer(seed=6)
    config = TransformerConfiguration("baseline", params)
    images = np.random.default_rng(3).random((16, 784))
    labels = np.zeros(16, dtype=np.int64)

    def baseline(images_batch):
        return predict(images_batch, params)

    row = measure_transformer_gpu(
        config,
        images,
        labels,
        baseline,
        device=torch.device("cuda:0"),
        batch_size=8,
        warmup=1,
        repeats=2,
    )
    assert row.throughput_per_s > 0.0
    assert row.peak_allocated_bytes > 0
    assert row.dtype == "float32"
