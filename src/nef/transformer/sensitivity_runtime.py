"""Time the one-site transformer sensitivity rows under NumPy and PyTorch."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from nef.bench.protocol import machine_description
from nef.data.fashion_mnist import load_fashion_mnist
from nef.train import split_train_validation
from nef.transformer.convert import RECOVERY_STEPS, TransformerConfiguration, recover
from nef.transformer.model import loss_and_accuracy, predict
from nef.transformer.runtime import (
    AccuracyMismatch,
    DualMeasurement,
    measure_dual,
    require_published_baseline,
    write_csv,
)
from nef.transformer.sensitivity import (
    ROW_NAMES,
    convert_site,
    require_one_shape,
    require_sensitivity_shapes,
    specification_rows,
    tolerance_label,
)
from nef.transformer.train import load_checkpoint

ACCURACY_TOLERANCE = 0.0001
PUBLISHED_ACCURACY = {
    "baseline": 0.8744,
    "block 0 ffn prune 10%": 0.8709,
    "block 0 ffn prune 10% + recover": 0.8728,
    "block 0 ffn prune 20%": 0.8640,
    "block 0 ffn prune 20% + recover": 0.8727,
    "block 0 ffn prune 30%": 0.8529,
    "block 0 ffn prune 30% + recover": 0.8691,
    "block 1 ffn prune 10%": 0.8748,
    "block 1 ffn prune 10% + recover": 0.8721,
    "block 1 ffn prune 20%": 0.8747,
    "block 1 ffn prune 20% + recover": 0.8742,
    "block 1 ffn prune 30%": 0.8744,
    "block 1 ffn prune 30% + recover": 0.8722,
    "block 0 head prune 1": 0.8275,
    "block 0 head prune 1 + recover": 0.8644,
    "block 1 head prune 1": 0.8516,
    "block 1 head prune 1 + recover": 0.8678,
}
PUBLISHED_LABELS = {
    "block 0 ffn prune 10%": "high",
    "block 0 ffn prune 20%": "medium",
    "block 0 ffn prune 30%": "medium",
    "block 1 ffn prune 10%": "high",
    "block 1 ffn prune 20%": "high",
    "block 1 ffn prune 30%": "high",
    "block 0 head prune 1": "low",
    "block 1 head prune 1": "medium",
}


def labels_for(rows: list[DualMeasurement], required: float, runtime: str) -> dict[str, str]:
    by_name = {row.name: row for row in rows}
    labels: dict[str, str] = {}
    for spec in specification_rows():
        if spec.method == "baseline" or spec.recover:
            continue
        plain = by_name[spec.name]
        recovered = by_name[f"{spec.name} + recover"]
        plain_accuracy = plain.numpy.accuracy if runtime == "numpy" else plain.torch.accuracy
        recovered_accuracy = (
            recovered.numpy.accuracy if runtime == "numpy" else recovered.torch.accuracy
        )
        labels[spec.name] = tolerance_label(plain_accuracy, recovered_accuracy, required)
    return labels


def require_published_accuracies(rows: list[DualMeasurement]) -> None:
    names = [row.name for row in rows]
    if names != list(ROW_NAMES):
        raise SystemExit(f"sensitivity runtime rows are {names}, expected {list(ROW_NAMES)}")
    for row in rows:
        published = PUBLISHED_ACCURACY[row.name]
        if abs(row.numpy.accuracy - published) > ACCURACY_TOLERANCE:
            raise SystemExit(
                f"{row.name} NumPy accuracy {row.numpy.accuracy:.6f} is outside "
                f"{published:.4f} ± {ACCURACY_TOLERANCE}"
            )


def require_published_labels(labels: dict[str, str]) -> None:
    if labels != PUBLISHED_LABELS:
        raise SystemExit(f"NumPy sensitivity labels are {labels}, expected {PUBLISHED_LABELS}")


def render_report(
    rows: list[DualMeasurement],
    *,
    baseline_accuracy: float,
    floor: float,
    hardware: str,
    batch_size: int,
    warmup: int,
    repeats: int,
) -> str:
    required = floor * baseline_accuracy
    numpy_labels = labels_for(rows, required, "numpy")
    torch_labels = labels_for(rows, required, "torch")
    lines = [
        "# Transformer sensitivity PyTorch runtime",
        "",
        "The one-site sensitivity rows were timed in NumPy. This note scores and times the same 17 rows again with a float64 PyTorch forward, on the same machine and in the same process as a NumPy re-timing.",
        "",
        "The specification is `docs/specs/transformer-sensitivity-runtime.md`. The NumPy sensitivity note and the frontier notes are unchanged.",
        "",
        "## Protocol",
        "",
        f"Hardware: {hardware if hardware.endswith('.') else hardware + '.'}",
        "",
        f"The checkpoint re-scored at test accuracy {baseline_accuracy:.4f}. The floor is {floor:.2f} of that re-score, {required:.4f}. NumPy and PyTorch must agree on accuracy within 1e-12 for every row. A larger gap fails the run.",
        "",
        f"Recovery is {RECOVERY_STEPS} Adam steps. Latency times one batch of {batch_size} test images. {warmup} warmup iterations are discarded and {repeats} iterations are kept. For each row NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.",
        "",
        "A pair is **high** when the unrecovered row clears the floor, **medium** when only the recovered row does, and **low** when the recovered row still misses. Each runtime labels the pairs from its own accuracies.",
        "",
        "## Results",
        "",
        "| Config | Acc | FLOPs | Bytes | NumPy p50 ms | NumPy /s | Torch p50 ms | Torch /s | NumPy label | PyTorch label |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        plain_name = row.name.removesuffix(" + recover")
        numpy_label = numpy_labels.get(plain_name, "")
        torch_label = torch_labels.get(plain_name, "")
        lines.append(
            f"| {row.name} | {row.numpy.accuracy:.4f} | {row.flops} | {row.stored_bytes} | "
            f"{row.numpy.latency_p50_s * 1000:.3f} | {row.numpy.throughput_per_s:.1f} | "
            f"{row.torch.latency_p50_s * 1000:.3f} | {row.torch.throughput_per_s:.1f} | "
            f"{numpy_label} | {torch_label} |"
        )
    lines.extend(["", "## Labels", ""])
    if numpy_labels == torch_labels == PUBLISHED_LABELS:
        lines.append(
            "NumPy and PyTorch assign the same labels as the published sensitivity note."
        )
    elif numpy_labels == torch_labels:
        lines.append(
            "NumPy and PyTorch assign the same labels, and those labels differ from the published sensitivity note."
        )
    else:
        lines.append("NumPy and PyTorch assign different labels. That difference is the result.")
    lines.extend(["", "## Reading", ""])
    lines.extend(_reading(rows, numpy_labels, torch_labels, required))
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "This is float64 on CPU, one batch size, one thread per timed loop. "
            f"NumPy reported {rows[0].numpy.blas_threads}. PyTorch reported {rows[0].torch.blas_threads}. "
            "A CUDA build of PyTorch may be installed and still unused. "
            "Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. "
            "This table covers the 17 sensitivity rows only. It does not replace the transformer frontier choice.",
            "",
        ]
    )
    return "\n".join(lines)


def _reading(
    rows: list[DualMeasurement],
    numpy_labels: dict[str, str],
    torch_labels: dict[str, str],
    required: float,
) -> list[str]:
    by_name = {row.name: row for row in rows}
    notes: list[str] = []
    for name in (
        "block 1 ffn prune 30%",
        "block 0 ffn prune 30%",
        "block 0 head prune 1",
        "block 1 head prune 1",
    ):
        plain = by_name[name]
        recovered = by_name[f"{name} + recover"]
        notes.append(
            f"{name} scored {plain.numpy.accuracy:.4f} and {recovered.numpy.accuracy:.4f} after recovery. "
            f"The floor is {required:.4f}. "
            f"NumPy labels the pair {numpy_labels[name]}; PyTorch labels it {torch_labels[name]}. "
            f"NumPy throughput was {plain.numpy.throughput_per_s:.1f}; "
            f"PyTorch throughput was {plain.torch.throughput_per_s:.1f}."
        )
    notes.append(
        "These labels do not replace the published transformer choice in docs/report/transformer.md."
    )
    return notes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Time the one-site transformer sensitivity rows under NumPy and PyTorch."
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
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/runs/transformer-sensitivity-runtime"),
    )
    parser.add_argument("--publish", type=Path, default=None)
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
    except Exception as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from error

    train_x, train_y, _val_x, _val_y = split_train_validation(
        dataset.train_images, dataset.train_labels, validation_size=5_000
    )

    def baseline_predict(images, _params=trained.params):
        return predict(images, _params)

    finished: list[DualMeasurement] = []
    built: list[TransformerConfiguration] = []
    plain: dict[str, object] = {}
    try:
        for spec in specification_rows():
            if not spec.recover:
                converted = convert_site(trained.params, spec)
                plain[spec.name] = converted
            else:
                print(f"recovering {spec.name}", flush=True)
                converted = recover(
                    plain[spec.name.removesuffix(" + recover")],
                    train_x,
                    train_y,
                    steps=RECOVERY_STEPS,
                )
            config = TransformerConfiguration(spec.name, converted)
            require_one_shape(config)
            built.append(config)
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
                f"{row.name:<40} acc {row.numpy.accuracy:.4f}  "
                f"numpy {row.numpy.throughput_per_s:.1f}/s  "
                f"torch {row.torch.throughput_per_s:.1f}/s",
                flush=True,
            )
        require_sensitivity_shapes(trained.params, built)
        require_published_accuracies(finished)
        required = args.quality_floor * baseline_accuracy
        require_published_labels(labels_for(finished, required, "numpy"))
    except AccuracyMismatch as error:
        _write_partial(args.output_dir, finished)
        print(error, file=sys.stderr)
        raise SystemExit(1) from error
    except Exception as error:
        _write_partial(args.output_dir, finished)
        print(error, file=sys.stderr)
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
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "results.csv", finished)
    (args.output_dir / "report.md").write_text(report)
    if args.publish is not None:
        args.publish.mkdir(parents=True, exist_ok=True)
        (args.publish / "transformer-sensitivity-runtime.md").write_text(report)
    print(f"wrote {args.output_dir}", flush=True)


def _write_partial(output: Path, finished: list[DualMeasurement]) -> None:
    if not finished:
        return
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "results.csv", finished)
    (output / "failed.txt").write_text(f"wrote {len(finished)} finished rows\n")


if __name__ == "__main__":
    main()
