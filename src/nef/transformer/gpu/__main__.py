"""Time the published transformer grid on a CUDA device."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from nef.bench.protocol import machine_description
from nef.data.fashion_mnist import load_fashion_mnist
from nef.gpu.device import probe_device
from nef.train import split_train_validation
from nef.transformer.convert import build_configurations
from nef.transformer.gpu.measure import measure_transformer_gpu
from nef.transformer.gpu.report import render_missing_cuda_report, render_report, write_csv
from nef.transformer.model import loss_and_accuracy, predict
from nef.transformer.runtime import BaselineMismatch, require_published_baseline
from nef.transformer.train import load_checkpoint


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Time the published transformer conversions on a CUDA device "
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
    parser.add_argument("--recovery-steps", type=int, default=400)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/runs/transformer-gpu"),
    )
    parser.add_argument(
        "--publish",
        type=Path,
        default=None,
        help="Also write transformer-gpu.md into this directory.",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Print CUDA and NVML capability and exit without scoring the grid.",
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
    configs = build_configurations(
        trained.params, train_x, train_y, recovery_steps=args.recovery_steps
    )
    def baseline_predict(images, _params=trained.params):
        return predict(images, _params)

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        print(f"device {args.device} is not a usable CUDA device", file=sys.stderr)
        raise SystemExit(2)

    finished = []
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
                f"{row.name:<44} acc {row.accuracy:.4f}  "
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
        (args.publish / "transformer-gpu.md").write_text(report)
    print(f"wrote {output}", flush=True)


def _print_probe(probe) -> None:
    print(f"cuda_available={probe.cuda_available}")
    print(f"device_count={probe.device_count}")
    print(f"device_name={probe.device_name}")
    print(f"torch_version={probe.torch_version}")
    print(f"cuda_build={probe.cuda_build}")
    print(f"nvml_available={probe.nvml_available}")
    print(f"nvml_detail={probe.nvml_detail}")


def _write_status(output: Path, publish: Path | None, report: str, probe) -> None:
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
        (publish / "transformer-gpu.md").write_text(report)


def _write_partial(output: Path, finished: list) -> None:
    if not finished:
        return
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "results.csv", finished)
    (output / "failed.txt").write_text(f"wrote {len(finished)} finished rows\n")


if __name__ == "__main__":
    main()
