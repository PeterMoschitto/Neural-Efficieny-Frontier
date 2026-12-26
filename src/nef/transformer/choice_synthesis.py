"""Time the transformer rows that can still change the floor choice."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from nef.bench.protocol import machine_description
from nef.data.fashion_mnist import load_fashion_mnist
from nef.frontier.select import select_under_floor
from nef.train import split_train_validation
from nef.transformer.convert import (
    TransformerConfiguration,
    int8_dequant,
    low_rank_ffn,
    prune_ffn,
    prune_heads_and_ffn,
    recover,
)
from nef.transformer.ffn import assert_no_gelu_between_paired_factors
from nef.transformer.model import (
    block_n_heads,
    dominant_flops,
    loss_and_accuracy,
    parameter_bytes,
    predict,
)
from nef.transformer.runtime import (
    AccuracyMismatch,
    DualMeasurement,
    measure_dual,
    require_published_baseline,
    write_csv,
)
from nef.transformer.train import load_checkpoint

ACCURACY_TOLERANCE = 0.0001
REFERENCE_STEPS = 400
LONGER_STEPS = 800
CHOICE_NAME = "ffn prune 30% + recover"
COMBINED_NAME = "head prune 1 + ffn prune 30% + recover 800"
FACTORED_NAME = "ffn low-rank 0.25 of ffn prune 30% + recover + recover 800"

ROW_NAMES = (
    "baseline",
    CHOICE_NAME,
    f"int8 of {CHOICE_NAME}",
    COMBINED_NAME,
    f"int8 of {COMBINED_NAME}",
    FACTORED_NAME,
    f"int8 of {FACTORED_NAME}",
)

PUBLISHED_ACCURACY = {
    "baseline": 0.8744,
    CHOICE_NAME: 0.8688,
    f"int8 of {CHOICE_NAME}": 0.8691,
    COMBINED_NAME: 0.8678,
    f"int8 of {COMBINED_NAME}": 0.8685,
    FACTORED_NAME: 0.8683,
    f"int8 of {FACTORED_NAME}": 0.8678,
}

# name, flops, float bytes, heads, ffn width, factored
SHAPES = {
    CHOICE_NAME: (2147072, 498160, 4, 90, False),
    f"int8 of {CHOICE_NAME}": (2147072, 498160, 4, 90, False),
    COMBINED_NAME: (1831552, 431856, 3, 90, False),
    f"int8 of {COMBINED_NAME}": (1831552, 431856, 3, 90, False),
    FACTORED_NAME: (1698816, 393200, 4, 90, True),
    f"int8 of {FACTORED_NAME}": (1698816, 393200, 4, 90, True),
}
FACTORED_RANK = 16


def build_choice_synthesis_configurations(baseline, train_images, train_labels):
    if REFERENCE_STEPS != 400 or LONGER_STEPS != 800:
        raise SystemExit("recovery budgets must stay 400 and 800")
    recovered = recover(
        prune_ffn(baseline, 0.3),
        train_images,
        train_labels,
        steps=REFERENCE_STEPS,
    )
    combined = recover(
        prune_heads_and_ffn(baseline, 1, 0.3),
        train_images,
        train_labels,
        steps=LONGER_STEPS,
    )
    factored = recover(
        low_rank_ffn(recovered, 0.25),
        train_images,
        train_labels,
        steps=LONGER_STEPS,
    )
    configs = [
        TransformerConfiguration("baseline", baseline),
        TransformerConfiguration(CHOICE_NAME, recovered),
        _dequant(CHOICE_NAME, recovered),
        TransformerConfiguration(COMBINED_NAME, combined),
        _dequant(COMBINED_NAME, combined),
        TransformerConfiguration(FACTORED_NAME, factored),
        _dequant(FACTORED_NAME, factored),
    ]
    require_choice_synthesis_shapes(configs)
    return configs


def _dequant(recovered_name: str, recovered) -> TransformerConfiguration:
    return TransformerConfiguration(
        f"int8 of {recovered_name}",
        int8_dequant(recovered),
        forward_path="int8_dequant",
    )


def require_choice_synthesis_shapes(configs: list[TransformerConfiguration]) -> None:
    names = [config.name for config in configs]
    if names != list(ROW_NAMES):
        raise SystemExit(f"choice synthesis rows are {names}, expected {list(ROW_NAMES)}")
    for config in configs:
        if config.name == "baseline":
            continue
        flops, float_bytes, heads, width, factored = SHAPES[config.name]
        for index, block in enumerate(config.params.blocks):
            if block.w_o.shape[0] != 64:
                raise SystemExit(f"{config.name} changed residual width")
            if block_n_heads(block) != heads:
                raise SystemExit(f"{config.name} block {index} is not {heads} heads")
            if factored:
                if len(block.ffn.weights) != 4 or not block.ffn.is_factored:
                    raise SystemExit(
                        f"{config.name} block {index} is not a four-map factored FFN"
                    )
                assert_no_gelu_between_paired_factors(block.ffn)
                if block.ffn.expand_out != width:
                    raise SystemExit(
                        f"{config.name} block {index} expand width is not {width}"
                    )
                if block.ffn.weights[0].shape[0] != FACTORED_RANK:
                    raise SystemExit(
                        f"{config.name} block {index} rank is not {FACTORED_RANK}"
                    )
            else:
                if len(block.ffn.weights) != 2 or block.ffn.is_factored:
                    raise SystemExit(f"{config.name} block {index} is not a dense two-map FFN")
                if block.ffn.weights[0].shape[0] != width:
                    raise SystemExit(
                        f"{config.name} block {index} FFN width is not {width}"
                    )
        if dominant_flops(config.params) != flops:
            raise SystemExit(f"{config.name} FLOPs are not {flops}")
        if parameter_bytes(config.params) != float_bytes:
            raise SystemExit(f"{config.name} float bytes are not {float_bytes}")


def require_published_accuracies(rows: list[DualMeasurement]) -> None:
    names = [row.name for row in rows]
    if names != list(ROW_NAMES):
        raise SystemExit(
            f"choice synthesis rows are {names}, expected {list(ROW_NAMES)}"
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
        "# Transformer choice synthesis",
        "",
        "Later dual-kernel notes measured rows faster than the published transformer choice and kept that table unchanged. This note times the published choice and those rows under NumPy and PyTorch in one process.",
        "",
        "The specification is `docs/specs/transformer-choice-synthesis.md`. The published transformer report and the earlier notes are unchanged.",
        "",
        "## Protocol",
        "",
        f"Hardware: {hardware if hardware.endswith('.') else hardware + '.'}",
        "",
        f"The checkpoint re-scored at test accuracy {baseline_accuracy:.4f}. The floor is {floor:.2f} of that re-score, {required:.4f}. NumPy and PyTorch must agree on accuracy within 1e-12 for every row. A larger gap fails the run.",
        "",
        f"Recovery is Adam, learning rate 0.001, batch 128, seed 0. The published choice recovers for {REFERENCE_STEPS} steps. The combined row recovers for {LONGER_STEPS} steps. The factored row recovers {REFERENCE_STEPS} steps after the prune, then {LONGER_STEPS} steps after factoring. No recovery runs after quantization. Latency times one batch of {batch_size} test images. {warmup} warmup iterations are discarded and {repeats} iterations are kept. For each row NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.",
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
        lines.append(
            f"Both runtimes pick **{numpy_choice.chosen.name}**. "
            "That row is the transformer choice this note reports."
        )
    else:
        lines.append(
            f"The choices differ. NumPy picks **{numpy_choice.chosen.name}** and "
            f"PyTorch picks **{torch_choice.chosen.name}**. "
            "This note does not collapse those two choices into one row."
        )
    lines.extend(
        [
            "",
            "The published transformer table keeps its 400-step choice.",
            "",
            "## Reading",
            "",
        ]
    )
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
            "This table covers the seven synthesis rows only.",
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
    for name in ROW_NAMES:
        if name in {"baseline", CHOICE_NAME}:
            continue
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
        if reference is None or row.numpy.accuracy + 1e-12 < required:
            continue
        if (
            row.numpy.throughput_per_s > reference.numpy.throughput_per_s
            and row.torch.throughput_per_s > reference.torch.throughput_per_s
        ):
            notes.append(f"{name} is faster than {CHOICE_NAME} on both kernels.")
        elif (
            row.numpy.throughput_per_s <= reference.numpy.throughput_per_s
            and row.torch.throughput_per_s <= reference.torch.throughput_per_s
        ):
            notes.append(
                f"{name} clears the floor and stays slower than {CHOICE_NAME} on both kernels."
            )
        else:
            notes.append(
                f"The two kernels disagree on whether {name} is faster than {CHOICE_NAME}."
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
        description="Time the transformer rows that can still change the floor choice."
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
        default=Path("experiments/runs/transformer-choice-synthesis"),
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
    print("building choice synthesis rows", flush=True)
    configs = build_choice_synthesis_configurations(trained.params, train_x, train_y)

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
        (args.publish / "transformer-choice-synthesis.md").write_text(report)
    print(f"wrote {args.output_dir}", flush=True)


def _write_partial(output: Path, finished: list[DualMeasurement]) -> None:
    if not finished:
        return
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "results.csv", finished)
    (output / "failed.txt").write_text(f"wrote {len(finished)} finished rows\n")


if __name__ == "__main__":
    main()
