"""Synthesis GPU protocol: row list, missing-CUDA note, float32 device path."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nef.gpu.device import DeviceProbe
from nef.transformer.choice_synthesis import (
    COMBINED_NAME,
    FACTORED_NAME,
    ROW_NAMES,
)
from nef.transformer.choice_synthesis_gpu import (
    CPU_CHOICE,
    render_missing_cuda_report,
    require_row_names,
)
from nef.transformer.convert import (
    TransformerConfiguration,
    int8_dequant,
    low_rank_ffn,
    prune_ffn,
    prune_heads_and_ffn,
)
from nef.transformer.ffn import assert_no_gelu_between_paired_factors
from nef.transformer.gpu.device_forward import (
    build_resident_forward,
    predict_configuration_device,
)
from nef.transformer.model import block_n_heads, initialize_transformer, predict


def test_synthesis_gpu_rows_match_the_cpu_synthesis_list():
    require_row_names(list(ROW_NAMES))
    assert len(ROW_NAMES) == 7
    assert ROW_NAMES[4] == CPU_CHOICE
    assert CPU_CHOICE == f"int8 of {COMBINED_NAME}"
    with pytest.raises(SystemExit, match="synthesis GPU rows"):
        require_row_names(["baseline"])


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
    assert "choice_synthesis_gpu" in text
    assert "`False`" in text or "false" in text.lower()
    assert "transformer-gpu.md" not in text


def test_combined_int8_device_path_runs_with_three_heads():
    params = prune_heads_and_ffn(initialize_transformer(seed=1), 1, 0.3)
    assert block_n_heads(params.blocks[0]) == 3
    converted = int8_dequant(params)
    config = TransformerConfiguration(
        f"int8 of {COMBINED_NAME}",
        converted,
        forward_path="int8_dequant",
    )
    forward = build_resident_forward(config, device=torch.device("cpu"), dtype=torch.float32)
    images = torch.randn(2, 784, dtype=torch.float32)
    with torch.no_grad():
        logits = forward(images)
    assert logits.shape == (2, 10)
    assert torch.isfinite(logits).all()

    images_np = np.random.default_rng(1).random((3, 784))
    device_predict = predict_configuration_device(
        config, device=torch.device("cpu"), dtype=torch.float32
    )
    expected = predict(images_np, converted).astype(np.float32)
    got = device_predict(images_np).astype(np.float32)
    assert got == pytest.approx(expected, abs=2e-4)


def test_factored_int8_device_path_keeps_four_maps():
    pruned = prune_ffn(initialize_transformer(seed=2), 0.3)
    factored = low_rank_ffn(pruned, 0.25)
    for block in factored.blocks:
        assert_no_gelu_between_paired_factors(block.ffn)
        assert len(block.ffn.weights) == 4
    converted = int8_dequant(factored)
    config = TransformerConfiguration(
        f"int8 of {FACTORED_NAME}",
        converted,
        forward_path="int8_dequant",
    )
    forward = build_resident_forward(config, device=torch.device("cpu"), dtype=torch.float32)
    images = torch.randn(2, 784, dtype=torch.float32)
    with torch.no_grad():
        logits = forward(images)
    assert logits.shape == (2, 10)
    assert torch.isfinite(logits).all()
