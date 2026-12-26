"""Time the seven synthesis rows on a CUDA device."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from nef.bench.protocol import machine_description
from nef.data.fashion_mnist import load_fashion_mnist
from nef.frontier.select import select_under_floor
from nef.gpu.device import DeviceProbe, probe_device
from nef.train import split_train_validation
from nef.transformer.choice_synthesis import (
    ROW_NAMES,
    build_choice_synthesis_configurations,
    require_choice_synthesis_shapes,
)
from nef.transformer.convert import TransformerConfiguration
from nef.transformer.gpu.measure import TransformerGpuMeasurement, measure_transformer_gpu
from nef.transformer.gpu.report import write_csv
from nef.transformer.model import loss_and_accuracy, predict
from nef.transformer.runtime import BaselineMismatch, require_published_baseline
from nef.transformer.train import load_checkpoint

CPU_CHOICE = "int8 of head prune 1 + ffn prune 30% + recover 800"


def render_missing_cuda_report(probe: DeviceProbe, *, hardware: str) -> str:
    """Return the status note when this host cannot run the protocol."""
    lines = [
        "# Transformer choice synthesis on a CUDA device",
        "",
        "This note is the status of the synthesis GPU protocol on a host without a usable CUDA device. It is not a measured timing table.",
        "",
        "The specification is `docs/specs/transformer-choice-synthesis-gpu.md`. The command must not invent GPU latency, VRAM, utilization, or energy.",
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
        "No configuration was timed. Re-run `python -m nef.transformer.choice_synthesis_gpu --quality-floor 0.99 --publish docs/report` on a machine where `torch.cuda.is_available()` is true.",
        "",
        "## Limitations",
        "",
        "Energy and utilization are only claimed when NVML returns samples on a real device. This host did not open a CUDA context for the seven synthesis rows. The CPU synthesis note, the older transformer GPU note, and the MLP GPU note are separate measurements.",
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
    """Return the measured synthesis GPU note."""
    require_row_names([row.name for row in rows])
    required = floor * baseline_accuracy
    choice = select_under_floor(rows, baseline_accuracy, floor)
    nvml_line = (
        "NVML samples were present; utilization and energy columns are filled where power was readable."
        if rows and rows[0].nvml_present
        else "NVML was not present or did not return samples; energy and utilization stay empty."
    )
    lines = [
        "# Transformer choice synthesis on a CUDA device",
        "",
        "The CPU synthesis run named the transformer choice. This note times those same seven rows on a CUDA device.",
        "",
        "The specification is `docs/specs/transformer-choice-synthesis-gpu.md`. The converted weights still come from the NumPy transformer checkpoint. The question is whether the CPU synthesis choice still wins once the forward runs on the accelerator.",
        "",
        "## Protocol",
        "",
        f"Hardware: {hardware if hardware.endswith('.') else hardware + '.'}",
        "",
        f"Device: {probe.device_name}. Torch {probe.torch_version}, CUDA build {probe.cuda_build}. {nvml_line}",
        "",
        f"The checkpoint re-scored on NumPy float64 at test accuracy {baseline_accuracy:.4f}. The floor is {floor:.2f} of that re-score, {required:.4f}. GPU quality uses float32 predictions on the device; it is not required to match the published CPU float64 scores within 1e-12.",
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
        if chosen.name == CPU_CHOICE:
            lines.append("")
            lines.append(
                f"The GPU floor choice matches the CPU synthesis choice `{CPU_CHOICE}`."
            )
        else:
            lines.append("")
            lines.append(
                f"The GPU floor choice is **{chosen.name}**. "
                f"The CPU synthesis choice is `{CPU_CHOICE}`."
            )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "This is float32 on one CUDA device, one batch size, and one 100-iteration sample. "
            "Peak allocated bytes are the PyTorch caching allocator, not the NVML process footprint. "
            "Energy is mean NVML power times the timed window; it is not a board-level joule meter. "
            "The CPU synthesis note, the published transformer table, and the MLP GPU note are separate measurements.",
            "",
        ]
    )
    return "\n".join(lines)


def require_row_names(names: list[str]) -> None:
    if names != list(ROW_NAMES):
        raise SystemExit(f"synthesis GPU rows are {names}, expected {list(ROW_NAMES)}")


def require_synthesis_gpu_configurations(configs: list[TransformerConfiguration]) -> None:
    require_row_names([config.name for config in configs])
    require_choice_synthesis_shapes(configs)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Time the seven transformer synthesis rows on a CUDA device "
            "with optional NVML samples."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("experiments/runs/fashion-mnist-transformer.npz"),
    )
    parser.add_argument("--quality-floor", type=float, default=0.99)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/runs/transformer-choice-synthesis-gpu"),
    )
    parser.add_argument(
        "--publish",
        type=Path,
        default=None,
        help="Also write transformer-choice-synthesis-gpu.md into this directory.",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Print CUDA and NVML capability and exit without scoring the rows.",
    )
    args = parser.parse_args(argv)
    if not 0.0 < args.quality_floor <= 1.0:
        raise SystemExit(f"quality floor must lie in (0, 1], got {args.quality_floor}")

    probe = probe_device()
    if args.probe:
        _print_probe(probe)
        return

    hardware = machine_description()
    if not probe.cuda_available:
        report = render_missing_cuda_report(probe, hardware=hardware)
        _write_status(args.output_dir, args.publish, report, probe)
        print(
            "CUDA is not available; wrote the status note and did not invent timings.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    dataset = load_fashion_mnist(args.data_dir)
    trained = load_checkpoint(args.checkpoint)
    _loss, baseline_accuracy = loss_and_accuracy(
        dataset.test_images, dataset.test_labels, trained.params
    )
    try:
        require_published_baseline(baseline_accuracy)
    except BaselineMismatch as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from error

    train_x, train_y, _val_x, _val_y = split_train_validation(
        dataset.train_images, dataset.train_labels, validation_size=5_000
    )
    configs = build_choice_synthesis_configurations(trained.params, train_x, train_y)
    require_synthesis_gpu_configurations(configs)

    def baseline_predict(images, _params=trained.params):
        return predict(images, _params)

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        print(f"device {args.device} is not a usable CUDA device", file=sys.stderr)
        raise SystemExit(2)

    finished: list[TransformerGpuMeasurement] = []
    try:
        for config in configs:
            row = measure_transformer_gpu(
                config,
                dataset.test_images,
                dataset.test_labels,
                baseline_predict,
                device=device,
                batch_size=args.batch_size,
                warmup=args.warmup,
                repeats=args.repeats,
            )
            finished.append(row)
            energy = (
                f"{row.energy_per_example_j:.3e} J/ex"
                if row.energy_per_example_j is not None
                else "energy —"
            )
            print(
                f"{row.name:<64} acc {row.accuracy:.4f}  "
                f"p50 {row.latency_p50_s * 1000:.3f} ms  "
                f"{row.throughput_per_s:.1f}/s  "
                f"vram {row.peak_allocated_bytes / (1024 * 1024):.2f} MiB  "
                f"{energy}",
                flush=True,
            )
    except Exception as error:
        _write_partial(args.output_dir, finished)
        failed = configs[len(finished)].name if len(finished) < len(configs) else "unknown"
        print(f"failed on {failed}: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    device_line = (
        f"{hardware}. Device: {probe.device_name}. "
        f"Torch {probe.torch_version}, CUDA build {probe.cuda_build}. "
        f"NVML: {probe.nvml_detail}."
    )
    report = render_report(
        finished,
        baseline_accuracy=baseline_accuracy,
        floor=args.quality_floor,
        hardware=device_line,
        batch_size=args.batch_size,
        warmup=args.warmup,
        repeats=args.repeats,
        probe=probe,
    )
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "results.csv", finished)
    (output / "report.md").write_text(report)
    if args.publish is not None:
        args.publish.mkdir(parents=True, exist_ok=True)
        (args.publish / "transformer-choice-synthesis-gpu.md").write_text(report)
    print(f"wrote {output}", flush=True)


def _print_probe(probe: DeviceProbe) -> None:
    print(f"cuda_available={probe.cuda_available}")
    print(f"device_count={probe.device_count}")
    print(f"device_name={probe.device_name}")
    print(f"torch_version={probe.torch_version}")
    print(f"cuda_build={probe.cuda_build}")
    print(f"nvml_available={probe.nvml_available}")
    print(f"nvml_detail={probe.nvml_detail}")


def _write_status(
    output: Path, publish: Path | None, report: str, probe: DeviceProbe
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.md").write_text(report)
    (output / "probe.txt").write_text(
        "\n".join(
            [
                f"cuda_available={probe.cuda_available}",
                f"device_count={probe.device_count}",
                f"device_name={probe.device_name}",
                f"torch_version={probe.torch_version}",
                f"cuda_build={probe.cuda_build}",
                f"nvml_available={probe.nvml_available}",
                f"nvml_detail={probe.nvml_detail}",
                "",
            ]
        )
    )
    if publish is not None:
        publish.mkdir(parents=True, exist_ok=True)
        (publish / "transformer-choice-synthesis-gpu.md").write_text(report)


def _write_partial(output: Path, finished: list[TransformerGpuMeasurement]) -> None:
    if not finished:
        return
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "results.csv", finished)
    (output / "failed.txt").write_text(f"wrote {len(finished)} finished rows\n")


if __name__ == "__main__":
    main()
