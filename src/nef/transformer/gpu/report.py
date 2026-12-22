"""CSV and the transformer GPU-protocol note."""

from __future__ import annotations

import csv
from pathlib import Path

from nef.frontier.select import select_under_floor
from nef.gpu.device import DeviceProbe
from nef.transformer.gpu.measure import TransformerGpuMeasurement


def write_csv(path: Path, rows: list[TransformerGpuMeasurement]) -> None:
    """Write one row per configuration."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "name",
        "accuracy",
        "agreement",
        "flops",
        "stored_bytes",
        "latency_p50_s",
        "latency_p95_s",
        "throughput_per_s",
        "peak_allocated_bytes",
        "host_to_device_s",
        "utilization_mean_percent",
        "utilization_max_percent",
        "energy_per_example_j",
        "mean_power_w",
        "nvml_present",
        "device_name",
        "dtype",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "name": row.name,
                    "accuracy": row.accuracy,
                    "agreement": row.agreement,
                    "flops": row.flops,
                    "stored_bytes": row.stored_bytes,
                    "latency_p50_s": row.latency_p50_s,
                    "latency_p95_s": row.latency_p95_s,
                    "throughput_per_s": row.throughput_per_s,
                    "peak_allocated_bytes": row.peak_allocated_bytes,
                    "host_to_device_s": row.host_to_device_s,
                    "utilization_mean_percent": row.utilization_mean_percent,
                    "utilization_max_percent": row.utilization_max_percent,
                    "energy_per_example_j": row.energy_per_example_j,
                    "mean_power_w": row.mean_power_w,
                    "nvml_present": row.nvml_present,
                    "device_name": row.device_name,
                    "dtype": row.dtype,
                }
            )


def render_missing_cuda_report(probe: DeviceProbe, *, hardware: str) -> str:
    """Return the status note when this host cannot run the protocol."""
    lines = [
        "# Transformer GPU protocol",
        "",
        "This note is the status of the transformer GPU protocol on a host without a usable CUDA device. It is not a measured timing table.",
        "",
        "The specification is `docs/specs/transformer-gpu.md`. The command must not invent GPU latency, VRAM, utilization, or energy.",
        "",
        "## Probe",
        "",
        f"Hardware: {hardware if hardware.endswith('.') else hardware + '.'}",
        "",
        f"- CUDA available: `{probe.cuda_available}`",
        f"- Device count: `{probe.device_count}`",
        f"- Device name: `{probe.device_name}`",
        f"- Torch: `{probe.torch_version}`",
        f"- CUDA build: `{probe.cuda_build}`",
        f"- NVML: `{probe.nvml_available}` ({probe.nvml_detail})",
        "",
        "## Results",
        "",
        "No configuration was timed. Re-run `python -m nef.transformer.gpu --quality-floor 0.99 --publish docs/report` on a machine where `torch.cuda.is_available()` is true.",
        "",
        "## Limitations",
        "",
        "Energy and utilization are only claimed when NVML returns samples on a real device. This host did not open a CUDA context for the transformer grid. The CPU transformer reports and the MLP GPU note are separate measurements.",
        "",
    ]
    return "\n".join(lines)


def render_report(
    rows: list[TransformerGpuMeasurement],
    *,
    baseline_accuracy: float,
    floor: float,
    hardware: str,
    batch_size: int,
    warmup: int,
    repeats: int,
    probe: DeviceProbe,
) -> str:
    """Return the measured transformer GPU note."""
    required = floor * baseline_accuracy
    choice = select_under_floor(rows, baseline_accuracy, floor)
    nvml_line = (
        "NVML samples were present; utilization and energy columns are filled where power was readable."
        if rows and rows[0].nvml_present
        else "NVML was not present or did not return samples; energy and utilization stay empty."
    )
    lines = [
        "# Transformer GPU protocol",
        "",
        "The transformer conversion grid was timed on CPU under NumPy and under float64 PyTorch. This note times the same published grid on a CUDA device.",
        "",
        "The specification is `docs/specs/transformer-gpu.md`. The converted weights still come from the NumPy transformer checkpoint. The question is whether fewer FLOPs still mean lower latency once the work runs on the accelerator.",
        "",
        "## Protocol",
        "",
        f"Hardware: {hardware if hardware.endswith('.') else hardware + '.'}",
        "",
        f"Device: {probe.device_name}. Torch {probe.torch_version}, CUDA build {probe.cuda_build}. {nvml_line}",
        "",
        f"The checkpoint re-scored on NumPy float64 at test accuracy {baseline_accuracy:.4f}. The floor is {floor:.2f} of that re-score, {required:.4f}. GPU quality uses float32 predictions on the device; it is not required to match NumPy within 1e-12.",
        "",
        f"Latency times one batch of {batch_size} test images already resident on the device. {warmup} warmup iterations are discarded and {repeats} iterations are kept. Timing uses CUDA events after synchronization. Throughput divides the timed examples by the sum of the timed durations. Host-to-device copy of that batch is reported separately and is not part of p50, p95, or throughput.",
        "",
        "## Results",
        "",
        "| Config | Acc | FLOPs | Bytes | p50 ms | /s | Peak alloc MiB | Util % | J/example |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        util = (
            f"{row.utilization_mean_percent:.1f}"
            if row.utilization_mean_percent is not None
            else "—"
        )
        energy = (
            f"{row.energy_per_example_j:.3e}"
            if row.energy_per_example_j is not None
            else "—"
        )
        lines.append(
            f"| {row.name} | {row.accuracy:.4f} | {row.flops} | {row.stored_bytes} | "
            f"{row.latency_p50_s * 1000:.3f} | {row.throughput_per_s:.1f} | "
            f"{row.peak_allocated_bytes / (1024 * 1024):.2f} | {util} | {energy} |"
        )
    lines.extend(["", "## Choice under the floor", ""])
    if choice.chosen is None:
        assert choice.closest is not None
        lines.append(
            f"None cleared {choice.required_accuracy:.4f}. "
            f"Closest is {choice.closest.name} at accuracy {choice.closest.accuracy:.4f}."
        )
    else:
        chosen = choice.chosen
        lines.append(
            f"**{chosen.name}**, accuracy {chosen.accuracy:.4f}, "
            f"throughput {chosen.throughput_per_s:.1f} examples per second."
        )
    lines.extend(["", "## Reading", ""])
    lines.extend(_observations(rows, choice))
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "This is float32 on one CUDA device, one batch size, and one 100-iteration sample. "
            "Peak allocated bytes are the PyTorch caching allocator, not the NVML process footprint. "
            "Energy is mean NVML power times the timed window; it is not a board-level joule meter. "
            "The CPU transformer reports and the MLP GPU note are separate measurements.",
            "",
        ]
    )
    return "\n".join(lines)


def _observations(rows: list[TransformerGpuMeasurement], choice) -> list[str]:
    notes: list[str] = []
    by_name = {row.name: row for row in rows}
    baseline = by_name.get("baseline")
    scaled = by_name.get("int8 scaled")
    cpu_choice = by_name.get("ffn prune 30% + recover")
    if baseline is not None and scaled is not None:
        if scaled.throughput_per_s < baseline.throughput_per_s:
            notes.append(
                f"Scaled INT8 stayed slower than the baseline on device: "
                f"{scaled.throughput_per_s:.0f} against {baseline.throughput_per_s:.0f} examples per second."
            )
        elif scaled.throughput_per_s > baseline.throughput_per_s:
            notes.append(
                f"Scaled INT8 was faster than the baseline on device: "
                f"{scaled.throughput_per_s:.0f} against {baseline.throughput_per_s:.0f} examples per second. "
                "That reverses the CPU storage-versus-speed reading for this path."
            )
        else:
            notes.append("Scaled INT8 matched the baseline throughput on this sample.")
    if choice.chosen is not None and baseline is not None:
        chosen = by_name[choice.chosen.name]
        if chosen.flops < baseline.flops and chosen.throughput_per_s <= baseline.throughput_per_s:
            notes.append(
                f"The floor choice **{chosen.name}** has fewer FLOPs than the baseline "
                f"({chosen.flops} against {baseline.flops}) and did not beat baseline throughput "
                f"({chosen.throughput_per_s:.1f} against {baseline.throughput_per_s:.1f})."
            )
        elif chosen.flops < baseline.flops and chosen.throughput_per_s > baseline.throughput_per_s:
            notes.append(
                f"The floor choice **{chosen.name}** has fewer FLOPs than the baseline "
                f"({chosen.flops} against {baseline.flops}) and was faster on device "
                f"({chosen.throughput_per_s:.1f} against {baseline.throughput_per_s:.1f})."
            )
    if choice.chosen is not None and cpu_choice is not None:
        if choice.chosen.name == cpu_choice.name:
            notes.append(
                "The GPU floor choice matches the CPU choice `ffn prune 30% + recover`."
            )
        else:
            notes.append(
                f"The GPU floor choice is **{choice.chosen.name}**, not the CPU choice "
                f"`ffn prune 30% + recover`."
            )
    if rows and rows[0].energy_per_example_j is None:
        notes.append(
            "Energy per inference was not claimed because NVML power samples were missing."
        )
    return notes
