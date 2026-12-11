"""Time the conversion grid and choose the fastest row that clears the floor."""

from __future__ import annotations

import argparse
from pathlib import Path

from nef.bench.protocol import machine_description, measure, predict_configuration
from nef.convert.grid import build_configurations
from nef.data.fashion_mnist import load_fashion_mnist
from nef.frontier.report import render_report, write_csv, write_frontier_plot
from nef.frontier.select import select_under_floor
from nef.train import load_checkpoint, split_train_validation


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Time every conversion and pick the fastest one above the quality floor."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("experiments/runs/fashion-mnist-baseline.npz"),
    )
    parser.add_argument("--quality-floor", type=float, default=0.99)
    parser.add_argument("--objective", default="throughput")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--recovery-steps", type=int, default=400)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/runs/frontier"),
    )
    parser.add_argument(
        "--publish",
        type=Path,
        default=None,
        help="Also write v1-fashion-mnist.md and frontier.png into this directory.",
    )
    args = parser.parse_args(argv)

    dataset = load_fashion_mnist(args.data_dir)
    trained = load_checkpoint(args.checkpoint)
    train_x, train_y, _val_x, _val_y = split_train_validation(
        dataset.train_images, dataset.train_labels, validation_size=5_000
    )
    configs = build_configurations(
        trained.params, train_x, train_y, recovery_steps=args.recovery_steps
    )
    baseline_predict = predict_configuration(configs[0])
    measurements = []
    for config in configs:
        row = measure(
            config,
            dataset.test_images,
            dataset.test_labels,
            baseline_predict,
            batch_size=args.batch_size,
            warmup=args.warmup,
            repeats=args.repeats,
        )
        measurements.append(row)
        print(
            f"{row.name:<36} acc {row.accuracy:.4f}  agree {row.agreement:.4f}  "
            f"p50 {row.latency_p50_s * 1000:.3f} ms  "
            f"{row.throughput_per_s:.1f}/s",
            flush=True,
        )
    selection = select_under_floor(
        measurements,
        baseline_accuracy=measurements[0].accuracy,
        floor=args.quality_floor,
        objective=args.objective,
    )
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "results.csv", measurements)
    write_frontier_plot(output / "frontier.png", measurements, selection)
    report = render_report(
        measurements,
        selection,
        f"{machine_description()}. Timed loop: {measurements[0].blas_threads}.",
        batch_size=args.batch_size,
        warmup=args.warmup,
        repeats=args.repeats,
    )
    (output / "report.md").write_text(report)
    if args.publish is not None:
        args.publish.mkdir(parents=True, exist_ok=True)
        (args.publish / "v1-fashion-mnist.md").write_text(report)
        write_frontier_plot(args.publish / "frontier.png", measurements, selection)
    if selection.chosen is None:
        assert selection.closest is not None
        print(
            f"none cleared {selection.required_accuracy:.4f}; "
            f"closest is {selection.closest.name}",
            flush=True,
        )
    else:
        print(
            f"chosen {selection.chosen.name}  "
            f"acc {selection.chosen.accuracy:.4f}  "
            f"{selection.chosen.throughput_per_s:.1f}/s",
            flush=True,
        )
    print(f"wrote {output}", flush=True)


if __name__ == "__main__":
    main()
