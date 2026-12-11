"""Time the version-1 grid under NumPy and PyTorch."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from nef.bench.protocol import machine_description, predict_configuration
from nef.convert.grid import Configuration, build_configurations
from nef.data.fashion_mnist import load_fashion_mnist
from nef.nn.metrics import loss_and_accuracy
from nef.runtime.compare import AccuracyMismatch, measure_dual
from nef.runtime.report import render_report, write_csv
from nef.sensitivity.grid import BaselineMismatch, require_published_baseline
from nef.train import load_checkpoint, split_train_validation


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Time the version-1 conversions under NumPy and under PyTorch."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("experiments/runs/fashion-mnist-baseline.npz"),
    )
    parser.add_argument("--quality-floor", type=float, default=0.99)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--recovery-steps", type=int, default=400)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/runs/runtime"))
    parser.add_argument(
        "--publish",
        type=Path,
        default=None,
        help="Also write pytorch-runtime.md into this directory.",
    )
    args = parser.parse_args(argv)
    if not 0.0 < args.quality_floor <= 1.0:
        raise SystemExit(f"quality floor must lie in (0, 1], got {args.quality_floor}")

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
    baseline_predict = predict_configuration(Configuration("baseline", trained.params))
    finished: list = []
    try:
        for config in configs:
            row = measure_dual(
                config,
                dataset.test_images,
                dataset.test_labels,
                baseline_predict,
                batch_size=args.batch_size,
                warmup=args.warmup,
                repeats=args.repeats,
            )
            finished.append(row)
            print(
                f"{row.name:<36} acc {row.numpy.accuracy:.4f}  "
                f"numpy {row.numpy.throughput_per_s:.1f}/s  "
                f"torch {row.torch.throughput_per_s:.1f}/s",
                flush=True,
            )
    except AccuracyMismatch as error:
        _write_partial(args.output_dir, finished)
        print(error, file=sys.stderr)
        raise SystemExit(1) from error
    except Exception as error:
        _write_partial(args.output_dir, finished)
        failed = configs[len(finished)].name if len(finished) < len(configs) else "unknown"
        print(f"failed on {failed}: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    hardware = (
        f"{machine_description()}. "
        f"NumPy timed loop: {finished[0].numpy.blas_threads}. "
        f"PyTorch timed loop: {finished[0].torch.blas_threads}."
    )
    report = render_report(
        finished,
        baseline_accuracy=baseline_accuracy,
        floor=args.quality_floor,
        hardware=hardware,
        batch_size=args.batch_size,
        warmup=args.warmup,
        repeats=args.repeats,
    )
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "results.csv", finished)
    (output / "report.md").write_text(report)
    if args.publish is not None:
        args.publish.mkdir(parents=True, exist_ok=True)
        (args.publish / "pytorch-runtime.md").write_text(report)
    print(f"wrote {output}", flush=True)


def _write_partial(output: Path, finished: list) -> None:
    if not finished:
        return
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "results.csv", finished)
    (output / "failed.txt").write_text(f"wrote {len(finished)} finished rows\n")


if __name__ == "__main__":
    main()
