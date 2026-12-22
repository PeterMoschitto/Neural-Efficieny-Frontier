"""Time the longer post-factor recovery rows under NumPy and PyTorch."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from nef.bench.protocol import machine_description
from nef.data.fashion_mnist import load_fashion_mnist
from nef.frontier.select import select_under_floor
from nef.train import split_train_validation
from nef.transformer.lowrank_choice import CHOICE_NAME
from nef.transformer.lowrank_choice_longer_recovery import (
    FIRST_RECOVERY_STEPS,
    LONGER_STEPS,
    LOWRANK_025_LONGER_NAME,
    LOWRANK_025_NAME,
    LOWRANK_05_LONGER_NAME,
    LOWRANK_05_NAME,
    REFERENCE_STEPS,
    ROW_NAMES,
    build_lowrank_choice_longer_recovery_configurations,
    require_lowrank_choice_longer_recovery_shapes,
)
from nef.transformer.lowrank_choice_recovery import (
    LOWRANK_025_RECOVER_NAME,
    LOWRANK_05_RECOVER_NAME,
)
from nef.transformer.model import loss_and_accuracy, predict
from nef.transformer.runtime import (
    AccuracyMismatch,
    DualMeasurement,
    measure_dual,
    require_published_baseline,
    write_csv,
)
from nef.transformer.train import load_checkpoint

ACCURACY_TOLERANCE = 0.0001
PUBLISHED_ACCURACY = {
    "baseline": 0.8744,
    CHOICE_NAME: 0.8688,
    LOWRANK_05_NAME: 0.8614,
    LOWRANK_05_RECOVER_NAME: 0.8630,
    LOWRANK_05_LONGER_NAME: 0.8743,
    LOWRANK_025_NAME: 0.8137,
    LOWRANK_025_RECOVER_NAME: 0.8639,
    LOWRANK_025_LONGER_NAME: 0.8683,
}


def require_published_accuracies(rows: list[DualMeasurement]) -> None:
    names = [row.name for row in rows]
    if names != list(ROW_NAMES):
        raise SystemExit(
            f"lowrank-choice longer-recovery runtime rows are {names}, "
            f"expected {list(ROW_NAMES)}"
        )
    for row in rows:
        published = PUBLISHED_ACCURACY[row.name]
        if abs(row.numpy.accuracy - published) > ACCURACY_TOLERANCE:
            raise SystemExit(
                f"{row.name} NumPy accuracy {row.numpy.accuracy:.6f} is outside "
                f"{published:.4f} ± {ACCURACY_TOLERANCE}"
            )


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
    numpy_choice = select_under_floor([row.numpy for row in rows], baseline_accuracy, floor)
    torch_choice = select_under_floor([row.torch for row in rows], baseline_accuracy, floor)
    lines = [
        "# Transformer longer recovery after low-rank of the floor choice PyTorch runtime",
        "",
        "The 800-step post-factor recovery rows were timed in NumPy. This note times the same eight rows again with a float64 PyTorch forward, on the same machine and in the same process as a NumPy re-timing.",
        "",
        "The specification is `docs/specs/transformer-lowrank-choice-longer-recovery-runtime.md`. The NumPy longer post-factor recovery note and the earlier dual-kernel notes are unchanged.",
        "",
        "## Protocol",
        "",
        f"Hardware: {hardware if hardware.endswith('.') else hardware + '.'}",
        "",
        f"The checkpoint re-scored at test accuracy {baseline_accuracy:.4f}. The floor is {floor:.2f} of that re-score, {required:.4f}. NumPy and PyTorch must agree on accuracy within 1e-12 for every row. A larger gap fails the run.",
        "",
        f"Recovery is {FIRST_RECOVERY_STEPS} Adam steps after the prune. After factoring, the reference budget is {REFERENCE_STEPS} steps and the longer budget is {LONGER_STEPS} steps. The 800-step recovery starts from the factored net. Latency times one batch of {batch_size} test images. {warmup} warmup iterations are discarded and {repeats} iterations are kept. For each row NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.",
        "",
        "## Results",
        "",
        "| Config | Acc | FLOPs | Bytes | NumPy p50 ms | NumPy /s | Torch p50 ms | Torch /s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row.name} | {row.numpy.accuracy:.4f} | {row.flops} | {row.stored_bytes} | "
            f"{row.numpy.latency_p50_s * 1000:.3f} | {row.numpy.throughput_per_s:.1f} | "
            f"{row.torch.latency_p50_s * 1000:.3f} | {row.torch.throughput_per_s:.1f} |"
        )
    lines.extend(["", "## Choice under the floor", ""])
    lines.append(_choice_line("NumPy", numpy_choice))
    lines.append("")
    lines.append(_choice_line("PyTorch", torch_choice))
    lines.append("")
    if numpy_choice.chosen is None or torch_choice.chosen is None:
        lines.append(
            "At least one runtime had no row above the floor. The floor was not lowered."
        )
    elif numpy_choice.chosen.name == torch_choice.chosen.name:
        lines.append(f"Both runtimes pick **{numpy_choice.chosen.name}**.")
    else:
        lines.append(
            f"The choices differ. NumPy picks **{numpy_choice.chosen.name}** and "
            f"PyTorch picks **{torch_choice.chosen.name}**."
        )
    lines.extend(["", "## Reading", ""])
    lines.extend(_reading(rows, required))
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "This is float64 on CPU, one batch size, one thread per timed loop. "
            f"NumPy reported {rows[0].numpy.blas_threads}. PyTorch reported {rows[0].torch.blas_threads}. "
            "A CUDA build of PyTorch may be installed and still unused. "
            "Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. "
            "This table covers the eight longer post-factor recovery rows only.",
            "",
        ]
    )
    return "\n".join(lines)


def _choice_line(runtime: str, selection) -> str:
    if selection.chosen is None:
        assert selection.closest is not None
        return (
            f"{runtime}: none cleared {selection.required_accuracy:.4f}. "
            f"Closest is {selection.closest.name} at accuracy {selection.closest.accuracy:.4f}."
        )
    chosen = selection.chosen
    return (
        f"{runtime}: **{chosen.name}**, accuracy {chosen.accuracy:.4f}, "
        f"throughput {chosen.throughput_per_s:.1f} examples per second."
    )


def _reading(rows: list[DualMeasurement], required: float) -> list[str]:
    by_name = {row.name: row for row in rows}
    notes: list[str] = []
    reference = by_name.get(CHOICE_NAME)
    for name in (
        LOWRANK_05_NAME,
        LOWRANK_05_RECOVER_NAME,
        LOWRANK_05_LONGER_NAME,
        LOWRANK_025_NAME,
        LOWRANK_025_RECOVER_NAME,
        LOWRANK_025_LONGER_NAME,
    ):
        row = by_name.get(name)
        if row is None:
            continue
        cleared = "clears" if row.numpy.accuracy + 1e-12 >= required else "misses"
        notes.append(
            f"{name} scored {row.numpy.accuracy:.4f}. "
            f"The floor is {required:.4f}, so the row {cleared} the floor. "
            f"NumPy throughput was {row.numpy.throughput_per_s:.1f}; "
            f"PyTorch throughput was {row.torch.throughput_per_s:.1f}."
        )
        if reference is not None and row.numpy.accuracy + 1e-12 >= required:
            if (
                row.numpy.throughput_per_s > reference.numpy.throughput_per_s
                and row.torch.throughput_per_s > reference.torch.throughput_per_s
            ):
                notes.append(
                    f"{name} is faster than {CHOICE_NAME} on both kernels."
                )
            elif (
                row.numpy.throughput_per_s <= reference.numpy.throughput_per_s
                and row.torch.throughput_per_s <= reference.torch.throughput_per_s
            ):
                notes.append(
                    f"{name} clears the floor and stays slower than "
                    f"{CHOICE_NAME} on both kernels."
                )
            else:
                notes.append(
                    f"The two kernels disagree on whether {name} is faster than "
                    f"{CHOICE_NAME}."
                )
    if reference is not None:
        notes.append(
            f"{CHOICE_NAME} scored {reference.numpy.accuracy:.4f}. "
            f"NumPy throughput was {reference.numpy.throughput_per_s:.1f}; "
            f"PyTorch throughput was {reference.torch.throughput_per_s:.1f}."
        )
    return notes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Time the longer post-factor recovery rows under NumPy and PyTorch."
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
        default=Path("experiments/runs/transformer-lowrank-choice-longer-recovery-runtime"),
    )
    parser.add_argument("--publish", type=Path, default=None)
    args = parser.parse_args(argv)
    if not 0.0 < args.quality_floor <= 1.0:
        raise SystemExit(f"quality floor must lie in (0, 1], got {args.quality_floor}")
    if FIRST_RECOVERY_STEPS != 400:
        raise SystemExit("first recovery budget must stay 400")
    if REFERENCE_STEPS != 400:
        raise SystemExit("reference post-factor recovery budget must stay 400")
    if LONGER_STEPS != 800:
        raise SystemExit("longer post-factor recovery budget must stay 800")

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
    print("building longer post-factor recovery rows", flush=True)
    configs = build_lowrank_choice_longer_recovery_configurations(
        trained.params, train_x, train_y
    )
    require_lowrank_choice_longer_recovery_shapes(configs)

    def baseline_predict(images, _params=trained.params):
        return predict(images, _params)

    finished: list[DualMeasurement] = []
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
                f"{row.name:<72} acc {row.numpy.accuracy:.4f}  "
                f"numpy {row.numpy.throughput_per_s:.1f}/s  "
                f"torch {row.torch.throughput_per_s:.1f}/s",
                flush=True,
            )
        require_published_accuracies(finished)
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
        (
            args.publish / "transformer-lowrank-choice-longer-recovery-runtime.md"
        ).write_text(report)
    print(f"wrote {args.output_dir}", flush=True)


def _write_partial(output: Path, finished: list[DualMeasurement]) -> None:
    if not finished:
        return
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "results.csv", finished)
    (output / "failed.txt").write_text(f"wrote {len(finished)} finished rows\n")


if __name__ == "__main__":
    main()
