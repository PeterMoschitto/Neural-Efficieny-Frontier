"""Measure one layer at a time and label each pair against the floor."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from nef.bench.protocol import machine_description, measure, predict_configuration
from nef.convert.grid import Configuration
from nef.convert.recover import recover
from nef.data.fashion_mnist import load_fashion_mnist
from nef.nn.metrics import loss_and_accuracy
from nef.sensitivity.grid import (
    BaselineMismatch,
    SensitivityFailure,
    convert_layer,
    require_published_baseline,
    specification_rows,
)
from nef.sensitivity.report import assign_labels, render_report, write_csv
from nef.train import load_checkpoint, split_train_validation


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Shrink one layer at a time and label the result against the quality floor."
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
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/runs/sensitivity"))
    parser.add_argument(
        "--publish",
        type=Path,
        default=None,
        help="Also write layer-sensitivity.md into this directory.",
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
    before = trained.params.weights[0].copy()
    baseline_predict = predict_configuration(Configuration("baseline", trained.params))
    required = args.quality_floor * baseline_accuracy
    plains: dict[tuple[str, str, float], object] = {}

    def score(spec):
        if spec.recover:
            params = recover(
                plains[(spec.layer_name, spec.method, spec.fraction)],
                train_x,
                train_y,
                steps=args.recovery_steps,
            )
        else:
            params = convert_layer(trained.params, spec)
            plains[(spec.layer_name, spec.method, spec.fraction)] = params
        measurement = measure(
            Configuration(spec.name, params),
            dataset.test_images,
            dataset.test_labels,
            baseline_predict,
            batch_size=args.batch_size,
            warmup=args.warmup,
            repeats=args.repeats,
        )
        print(
            f"{spec.name:<36} acc {measurement.accuracy:.4f}  "
            f"agree {measurement.agreement:.4f}  "
            f"p50 {measurement.latency_p50_s * 1000:.3f} ms  "
            f"{measurement.throughput_per_s:.1f}/s",
            flush=True,
        )
        return spec, measurement

    finished: list[tuple] = []
    try:
        for spec in specification_rows():
            try:
                finished.append(score(spec))
            except Exception as error:
                raise SensitivityFailure(spec.name, finished) from error
    except SensitivityFailure as error:
        _write_partial(args.output_dir, error)
        print(f"failed on {error.name}; wrote the rows that finished", file=sys.stderr)
        raise SystemExit(1) from error

    if not np.array_equal(before, trained.params.weights[0]):
        print("the checkpoint arrays changed during conversion", file=sys.stderr)
        raise SystemExit(1)

    specs = [spec for spec, _measurement in finished]
    measurements = [measurement for _spec, measurement in finished]
    scored = assign_labels(specs, measurements, required)
    hardware = f"{machine_description()}. Timed loop: {measurements[0].blas_threads}."
    report = render_report(
        scored,
        baseline_accuracy=baseline_accuracy,
        required_accuracy=required,
        floor=args.quality_floor,
        hardware=hardware,
        batch_size=args.batch_size,
        warmup=args.warmup,
        repeats=args.repeats,
    )
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "results.csv", scored)
    (output / "report.md").write_text(report)
    if args.publish is not None:
        args.publish.mkdir(parents=True, exist_ok=True)
        (args.publish / "layer-sensitivity.md").write_text(report)
    print(f"wrote {output}", flush=True)


def _write_partial(output: Path, error: SensitivityFailure) -> None:
    if not error.finished:
        return
    rows = [
        SimpleNamespace(spec=spec, measurement=measurement, label="")
        for spec, measurement in error.finished
    ]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "results.csv", rows)
    (output / "failed.txt").write_text(f"failed on {error.name}\n")


if __name__ == "__main__":
    main()
