"""Recovery after low-rank of the transformer floor choice."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from nef.bench.protocol import Measurement, machine_description
from nef.data.fashion_mnist import load_fashion_mnist
from nef.frontier.select import select_under_floor
from nef.train import split_train_validation
from nef.transformer.bench import measure_transformer
from nef.transformer.convert import (
    TransformerConfiguration,
    low_rank_ffn,
    prune_ffn,
    recover,
)
from nef.transformer.ffn import assert_no_gelu_between_paired_factors
from nef.transformer.lowrank_choice import (
    CHOICE_NAME,
    EXPECTED_FFN_WIDTH,
    EXPECTED_LOWRANK_025_BYTES,
    EXPECTED_LOWRANK_025_FLOPS,
    EXPECTED_LOWRANK_025_RANK,
    EXPECTED_LOWRANK_05_BYTES,
    EXPECTED_LOWRANK_05_FLOPS,
    EXPECTED_LOWRANK_05_RANK,
    LOWRANK_025_NAME,
    LOWRANK_05_NAME,
    PUBLISHED_BASELINE_ACCURACY,
    PUBLISHED_CHOICE_ACCURACY,
    ROW_NAMES as UNRECOVERED_ROW_NAMES,
    require_lowrank_choice_shapes,
)
from nef.transformer.model import (
    dominant_flops,
    loss_and_accuracy,
    parameter_bytes,
    predict,
)
from nef.transformer.train import load_checkpoint

Array = np.ndarray

ACCURACY_TOLERANCE = 0.0001
RECOVERY_STEPS = 400
PUBLISHED_LOWRANK_05_ACCURACY = 0.8614
PUBLISHED_LOWRANK_025_ACCURACY = 0.8137
LOWRANK_05_RECOVER_NAME = f"{LOWRANK_05_NAME} + recover"
LOWRANK_025_RECOVER_NAME = f"{LOWRANK_025_NAME} + recover"

ROW_NAMES = (
    "baseline",
    CHOICE_NAME,
    LOWRANK_05_NAME,
    LOWRANK_05_RECOVER_NAME,
    LOWRANK_025_NAME,
    LOWRANK_025_RECOVER_NAME,
)

_LOWRANK_EXPECTATIONS = {
    LOWRANK_05_NAME: (
        EXPECTED_LOWRANK_05_FLOPS,
        EXPECTED_LOWRANK_05_BYTES,
        EXPECTED_LOWRANK_05_RANK,
    ),
    LOWRANK_05_RECOVER_NAME: (
        EXPECTED_LOWRANK_05_FLOPS,
        EXPECTED_LOWRANK_05_BYTES,
        EXPECTED_LOWRANK_05_RANK,
    ),
    LOWRANK_025_NAME: (
        EXPECTED_LOWRANK_025_FLOPS,
        EXPECTED_LOWRANK_025_BYTES,
        EXPECTED_LOWRANK_025_RANK,
    ),
    LOWRANK_025_RECOVER_NAME: (
        EXPECTED_LOWRANK_025_FLOPS,
        EXPECTED_LOWRANK_025_BYTES,
        EXPECTED_LOWRANK_025_RANK,
    ),
}

PUBLISHED_ACCURACY = {
    CHOICE_NAME: PUBLISHED_CHOICE_ACCURACY,
    LOWRANK_05_NAME: PUBLISHED_LOWRANK_05_ACCURACY,
    LOWRANK_025_NAME: PUBLISHED_LOWRANK_025_ACCURACY,
}


def build_lowrank_choice_recovery_configurations(
    baseline,
    train_images: Array,
    train_labels: Array,
) -> list[TransformerConfiguration]:
    """The pinned rows for a second recovery after factoring the floor choice."""
    if RECOVERY_STEPS != 400:
        raise SystemExit("recovery budget must stay 400")
    recovered = recover(
        prune_ffn(baseline, 0.3),
        train_images,
        train_labels,
        steps=RECOVERY_STEPS,
    )
    factored_05 = low_rank_ffn(recovered, 0.5)
    factored_025 = low_rank_ffn(recovered, 0.25)
    configs = [
        TransformerConfiguration("baseline", baseline),
        TransformerConfiguration(CHOICE_NAME, recovered),
        TransformerConfiguration(LOWRANK_05_NAME, factored_05),
        TransformerConfiguration(
            LOWRANK_05_RECOVER_NAME,
            recover(factored_05, train_images, train_labels, steps=RECOVERY_STEPS),
        ),
        TransformerConfiguration(LOWRANK_025_NAME, factored_025),
        TransformerConfiguration(
            LOWRANK_025_RECOVER_NAME,
            recover(factored_025, train_images, train_labels, steps=RECOVERY_STEPS),
        ),
    ]
    require_lowrank_choice_recovery_shapes(configs)
    return configs


def require_lowrank_choice_recovery_shapes(
    configs: list[TransformerConfiguration],
) -> None:
    names = [config.name for config in configs]
    if names != list(ROW_NAMES):
        raise SystemExit(
            f"lowrank-choice recovery rows are {names}, expected {list(ROW_NAMES)}"
        )
    by_name = {config.name: config for config in configs}
    require_lowrank_choice_shapes([by_name[name] for name in UNRECOVERED_ROW_NAMES])
    for config in configs:
        if config.name in (LOWRANK_05_RECOVER_NAME, LOWRANK_025_RECOVER_NAME):
            _require_recovered_lowrank_shapes(config)


def _require_recovered_lowrank_shapes(config: TransformerConfiguration) -> None:
    expected_flops, expected_bytes, expected_rank = _LOWRANK_EXPECTATIONS[config.name]
    for index, block in enumerate(config.params.blocks):
        if block.w_o.shape[0] != 64:
            raise SystemExit(f"{config.name} changed residual width")
        ffn = block.ffn
        if len(ffn.weights) != 4:
            raise SystemExit(
                f"{config.name} block {index} still has a dense two-map FFN"
            )
        assert_no_gelu_between_paired_factors(ffn)
        if ffn.activations != ("identity", "gelu", "identity", "identity"):
            raise SystemExit(
                f"{config.name} block {index} activations are {ffn.activations}"
            )
        a1, b1, a2, b2 = ffn.weights
        if a1.shape != (expected_rank, 64):
            raise SystemExit(
                f"{config.name} block {index} A1 shape is {a1.shape}, "
                f"expected ({expected_rank}, 64)"
            )
        if b1.shape != (EXPECTED_FFN_WIDTH, expected_rank):
            raise SystemExit(
                f"{config.name} block {index} B1 shape is {b1.shape}, "
                f"expected ({EXPECTED_FFN_WIDTH}, {expected_rank})"
            )
        if a2.shape != (expected_rank, EXPECTED_FFN_WIDTH):
            raise SystemExit(
                f"{config.name} block {index} A2 shape is {a2.shape}, "
                f"expected ({expected_rank}, {EXPECTED_FFN_WIDTH})"
            )
        if b2.shape != (64, expected_rank):
            raise SystemExit(
                f"{config.name} block {index} B2 shape is {b2.shape}, "
                f"expected (64, {expected_rank})"
            )
    if dominant_flops(config.params) != expected_flops:
        raise SystemExit(f"{config.name} FLOPs are not {expected_flops}")
    if parameter_bytes(config.params) != expected_bytes:
        raise SystemExit(f"{config.name} float bytes are not {expected_bytes}")


def require_published_accuracies(rows: list[Measurement]) -> None:
    by_name = {row.name: row for row in rows}
    for name, published in PUBLISHED_ACCURACY.items():
        accuracy = by_name[name].accuracy
        if abs(accuracy - published) > ACCURACY_TOLERANCE:
            raise SystemExit(
                f"{name} accuracy {accuracy:.6f} is outside "
                f"{published:.4f} ± {ACCURACY_TOLERANCE}"
            )


def render_report(
    rows: list[Measurement],
    *,
    baseline_accuracy: float,
    floor: float,
    hardware: str,
    batch_size: int,
    warmup: int,
    repeats: int,
) -> str:
    required = floor * baseline_accuracy
    choice = select_under_floor(rows, baseline_accuracy, floor)
    by_name = {row.name: row for row in rows}
    lines = [
        "# Transformer recovery after low-rank of the floor choice",
        "",
        "The low-rank-of-choice notes timed explicit FFN factors of `ffn prune 30% + recover` with no recovery after factoring. Both fractions missed the 0.8657 floor. This note times a second 400-step recovery on those factored nets.",
        "",
        "The specification is `docs/specs/transformer-lowrank-choice-recovery.md`. The published transformer report, the low-rank-of-choice notes, and the earlier dual-kernel notes are unchanged. The floor is not lowered.",
        "",
        "## Protocol",
        "",
        f"Hardware: {hardware if hardware.endswith('.') else hardware + '.'}",
        "",
        f"The frozen transformer scored test accuracy {baseline_accuracy:.4f}. The floor is {floor:.2f} of that, {required:.4f}.",
        "",
        f"Recovery is {RECOVERY_STEPS} Adam steps after the prune, then another {RECOVERY_STEPS} Adam steps after factoring. Learning rate 0.001, batch 128, seed 0.",
        "",
        f"Latency times one batch of {batch_size}. {warmup} warmups discarded, {repeats} timed. Throughput is timed examples over the sum of timed durations.",
        "",
        "## Results",
        "",
        "| Config | Acc | Agree | FLOPs | Bytes | p50 ms | /s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row.name} | {row.accuracy:.4f} | {row.agreement:.4f} | {row.flops} | "
            f"{row.stored_bytes} | {row.latency_p50_s * 1000:.3f} | {row.throughput_per_s:.1f} |"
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
    lines.extend(_reading(by_name, required))
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "NumPy float64 on CPU, one batch size. The second recovery is the same "
            "400-step budget as the first. This run factors only the floor choice. "
            "The published transformer report and the earlier low-rank notes are "
            "separate measurements.",
            "",
        ]
    )
    return "\n".join(lines)


def _reading(by_name: dict[str, Measurement], required: float) -> list[str]:
    notes: list[str] = []
    reference = by_name.get(CHOICE_NAME)
    pairs = (
        (LOWRANK_05_NAME, LOWRANK_05_RECOVER_NAME),
        (LOWRANK_025_NAME, LOWRANK_025_RECOVER_NAME),
    )
    for unrecovered_name, recovered_name in pairs:
        unrecovered = by_name.get(unrecovered_name)
        recovered = by_name.get(recovered_name)
        if unrecovered is not None:
            cleared = (
                "clears" if unrecovered.accuracy + 1e-12 >= required else "misses"
            )
            notes.append(
                f"{unrecovered_name} scored {unrecovered.accuracy:.4f} at "
                f"{unrecovered.throughput_per_s:.1f}/s. "
                f"The floor is {required:.4f}, so the row {cleared} the floor."
            )
        if recovered is None:
            continue
        cleared = "clears" if recovered.accuracy + 1e-12 >= required else "misses"
        notes.append(
            f"{recovered_name} scored {recovered.accuracy:.4f} at "
            f"{recovered.throughput_per_s:.1f}/s with {recovered.flops} FLOPs "
            f"and {recovered.stored_bytes} stored bytes. "
            f"The floor is {required:.4f}, so the row {cleared} the floor."
        )
        if unrecovered is not None:
            if recovered.accuracy + 1e-12 >= unrecovered.accuracy:
                notes.append(
                    f"{recovered_name} raised accuracy from "
                    f"{unrecovered.accuracy:.4f} to {recovered.accuracy:.4f}."
                )
            else:
                notes.append(
                    f"{recovered_name} did not raise accuracy above the "
                    f"unrecovered row at {unrecovered.accuracy:.4f}."
                )
        if reference is not None and recovered.accuracy + 1e-12 >= required:
            if recovered.throughput_per_s > reference.throughput_per_s:
                notes.append(
                    f"{recovered_name} is faster than {CHOICE_NAME} at "
                    f"{reference.throughput_per_s:.1f}/s in this run."
                )
            else:
                notes.append(
                    f"{recovered_name} stays slower than {CHOICE_NAME} at "
                    f"{reference.throughput_per_s:.1f}/s in this run."
                )
    if reference is not None:
        notes.append(
            f"{CHOICE_NAME} scored {reference.accuracy:.4f} at "
            f"{reference.throughput_per_s:.1f}/s."
        )
    return notes


def write_csv(path: Path, rows: list[Measurement]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "name",
        "accuracy",
        "agreement",
        "flops",
        "stored_bytes",
        "latency_p50_s",
        "throughput_per_s",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: getattr(row, field) for field in fields})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Time a second recovery after low-rank of the transformer floor choice."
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
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/runs/transformer-lowrank-choice-recovery"),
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
    if abs(baseline_accuracy - PUBLISHED_BASELINE_ACCURACY) > ACCURACY_TOLERANCE:
        raise SystemExit(
            f"transformer baseline accuracy {baseline_accuracy:.6f} is outside "
            f"{PUBLISHED_BASELINE_ACCURACY:.4f} ± {ACCURACY_TOLERANCE}"
        )

    train_x, train_y, _val_x, _val_y = split_train_validation(
        dataset.train_images, dataset.train_labels, validation_size=5_000
    )
    configs = build_lowrank_choice_recovery_configurations(
        trained.params, train_x, train_y
    )

    def baseline_predict(images, _params=trained.params):
        return predict(images, _params)

    finished: list[Measurement] = []
    try:
        for config in configs:
            row = measure_transformer(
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
                f"{row.name:<64} acc {row.accuracy:.4f}  "
                f"p50 {row.latency_p50_s * 1000:.3f} ms  "
                f"{row.throughput_per_s:.1f}/s",
                flush=True,
            )
    except Exception as error:
        _write_partial(args.output_dir, finished)
        failed = configs[len(finished)].name if len(finished) < len(configs) else "unknown"
        raise SystemExit(f"failed on {failed}: {error}") from error

    require_published_accuracies(finished)
    hardware = machine_description()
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
        (args.publish / "transformer-lowrank-choice-recovery.md").write_text(report)
    print(f"wrote {output}", flush=True)


def _write_partial(output: Path, finished: list[Measurement]) -> None:
    if not finished:
        return
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "results.csv", finished)
    (output / "failed.txt").write_text(f"wrote {len(finished)} finished rows\n")


if __name__ == "__main__":
    main()
