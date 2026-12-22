"""Longer recovery after low-rank of the transformer floor choice."""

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
from nef.transformer.lowrank_choice import (
    CHOICE_NAME,
    LOWRANK_025_NAME,
    LOWRANK_05_NAME,
    PUBLISHED_BASELINE_ACCURACY,
    PUBLISHED_CHOICE_ACCURACY,
    RECOVERY_STEPS as FIRST_RECOVERY_STEPS,
    require_lowrank_choice_shapes,
    ROW_NAMES as UNRECOVERED_ROW_NAMES,
)
from nef.transformer.lowrank_choice_recovery import (
    LOWRANK_025_RECOVER_NAME,
    LOWRANK_05_RECOVER_NAME,
    _require_recovered_lowrank_shapes,
)
from nef.transformer.model import loss_and_accuracy, predict
from nef.transformer.train import load_checkpoint

Array = np.ndarray

ACCURACY_TOLERANCE = 0.0001
REFERENCE_STEPS = 400
LONGER_STEPS = 800
PUBLISHED_LOWRANK_05_ACCURACY = 0.8614
PUBLISHED_LOWRANK_025_ACCURACY = 0.8137
PUBLISHED_LOWRANK_05_RECOVER_ACCURACY = 0.8630
PUBLISHED_LOWRANK_025_RECOVER_ACCURACY = 0.8639
LOWRANK_05_LONGER_NAME = f"{LOWRANK_05_RECOVER_NAME} 800"
LOWRANK_025_LONGER_NAME = f"{LOWRANK_025_RECOVER_NAME} 800"

ROW_NAMES = (
    "baseline",
    CHOICE_NAME,
    LOWRANK_05_NAME,
    LOWRANK_05_RECOVER_NAME,
    LOWRANK_05_LONGER_NAME,
    LOWRANK_025_NAME,
    LOWRANK_025_RECOVER_NAME,
    LOWRANK_025_LONGER_NAME,
)

PUBLISHED_ACCURACY = {
    CHOICE_NAME: PUBLISHED_CHOICE_ACCURACY,
    LOWRANK_05_NAME: PUBLISHED_LOWRANK_05_ACCURACY,
    LOWRANK_05_RECOVER_NAME: PUBLISHED_LOWRANK_05_RECOVER_ACCURACY,
    LOWRANK_025_NAME: PUBLISHED_LOWRANK_025_ACCURACY,
    LOWRANK_025_RECOVER_NAME: PUBLISHED_LOWRANK_025_RECOVER_ACCURACY,
}

_LONGER_EXPECTATIONS = {
    LOWRANK_05_LONGER_NAME: (
        "ffn low-rank 0.5 of ffn prune 30% + recover + recover"
    ),
    LOWRANK_025_LONGER_NAME: (
        "ffn low-rank 0.25 of ffn prune 30% + recover + recover"
    ),
}


def build_lowrank_choice_longer_recovery_configurations(
    baseline,
    train_images: Array,
    train_labels: Array,
) -> list[TransformerConfiguration]:
    """The pinned rows for an 800-step recovery after factoring the floor choice."""
    if FIRST_RECOVERY_STEPS != 400:
        raise SystemExit("first recovery budget must stay 400")
    if REFERENCE_STEPS != 400:
        raise SystemExit("reference post-factor recovery budget must stay 400")
    if LONGER_STEPS != 800:
        raise SystemExit("longer post-factor recovery budget must stay 800")
    recovered = recover(
        prune_ffn(baseline, 0.3),
        train_images,
        train_labels,
        steps=FIRST_RECOVERY_STEPS,
    )
    factored_05 = low_rank_ffn(recovered, 0.5)
    factored_025 = low_rank_ffn(recovered, 0.25)
    configs = [
        TransformerConfiguration("baseline", baseline),
        TransformerConfiguration(CHOICE_NAME, recovered),
        TransformerConfiguration(LOWRANK_05_NAME, factored_05),
        TransformerConfiguration(
            LOWRANK_05_RECOVER_NAME,
            recover(factored_05, train_images, train_labels, steps=REFERENCE_STEPS),
        ),
        TransformerConfiguration(
            LOWRANK_05_LONGER_NAME,
            recover(factored_05, train_images, train_labels, steps=LONGER_STEPS),
        ),
        TransformerConfiguration(LOWRANK_025_NAME, factored_025),
        TransformerConfiguration(
            LOWRANK_025_RECOVER_NAME,
            recover(factored_025, train_images, train_labels, steps=REFERENCE_STEPS),
        ),
        TransformerConfiguration(
            LOWRANK_025_LONGER_NAME,
            recover(factored_025, train_images, train_labels, steps=LONGER_STEPS),
        ),
    ]
    require_lowrank_choice_longer_recovery_shapes(configs)
    return configs


def require_lowrank_choice_longer_recovery_shapes(
    configs: list[TransformerConfiguration],
) -> None:
    names = [config.name for config in configs]
    if names != list(ROW_NAMES):
        raise SystemExit(
            f"lowrank-choice longer-recovery rows are {names}, expected {list(ROW_NAMES)}"
        )
    by_name = {config.name: config for config in configs}
    require_lowrank_choice_shapes([by_name[name] for name in UNRECOVERED_ROW_NAMES])
    for config in configs:
        if config.name in (LOWRANK_05_RECOVER_NAME, LOWRANK_025_RECOVER_NAME):
            _require_recovered_lowrank_shapes(config)
        elif config.name in _LONGER_EXPECTATIONS:
            alias = TransformerConfiguration(
                _LONGER_EXPECTATIONS[config.name], config.params
            )
            _require_recovered_lowrank_shapes(alias)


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
        "# Transformer longer recovery after low-rank of the floor choice",
        "",
        "After a second 400-step recovery, both factored floor-choice rows still miss the 0.8657 floor. This note times an 800-step recovery on those factored nets.",
        "",
        "The specification is `docs/specs/transformer-lowrank-choice-longer-recovery.md`. The published transformer report, the 400-step post-factor recovery notes, and the earlier dual-kernel notes are unchanged. The floor is not lowered.",
        "",
        "## Protocol",
        "",
        f"Hardware: {hardware if hardware.endswith('.') else hardware + '.'}",
        "",
        f"The frozen transformer scored test accuracy {baseline_accuracy:.4f}. The floor is {floor:.2f} of that, {required:.4f}.",
        "",
        f"Recovery is {FIRST_RECOVERY_STEPS} Adam steps after the prune. After factoring, the reference budget is {REFERENCE_STEPS} steps and the longer budget is {LONGER_STEPS} steps. The 800-step recovery starts from the factored net. Learning rate 0.001, batch 128, seed 0.",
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
            "NumPy float64 on CPU, one batch size. The longer budget is fixed at "
            "800 steps and is not raised again if a row still misses. This run "
            "factors only the floor choice. The published transformer report and "
            "the 400-step post-factor recovery notes are separate measurements.",
            "",
        ]
    )
    return "\n".join(lines)


def _reading(by_name: dict[str, Measurement], required: float) -> list[str]:
    notes: list[str] = []
    reference = by_name.get(CHOICE_NAME)
    pairs = (
        (LOWRANK_05_RECOVER_NAME, LOWRANK_05_LONGER_NAME),
        (LOWRANK_025_RECOVER_NAME, LOWRANK_025_LONGER_NAME),
    )
    for short_name, longer_name in pairs:
        short = by_name.get(short_name)
        longer = by_name.get(longer_name)
        if short is not None:
            cleared = "clears" if short.accuracy + 1e-12 >= required else "misses"
            notes.append(
                f"{short_name} scored {short.accuracy:.4f} at "
                f"{short.throughput_per_s:.1f}/s. "
                f"The floor is {required:.4f}, so the row {cleared} the floor."
            )
        if longer is None:
            continue
        cleared = "clears" if longer.accuracy + 1e-12 >= required else "misses"
        notes.append(
            f"{longer_name} scored {longer.accuracy:.4f} at "
            f"{longer.throughput_per_s:.1f}/s with {longer.flops} FLOPs "
            f"and {longer.stored_bytes} stored bytes. "
            f"The floor is {required:.4f}, so the row {cleared} the floor."
        )
        if short is not None:
            if longer.accuracy + 1e-12 >= short.accuracy:
                notes.append(
                    f"{longer_name} raised accuracy from "
                    f"{short.accuracy:.4f} to {longer.accuracy:.4f}."
                )
            else:
                notes.append(
                    f"{longer_name} did not raise accuracy above the "
                    f"400-step row at {short.accuracy:.4f}."
                )
        if reference is not None and longer.accuracy + 1e-12 >= required:
            if longer.throughput_per_s > reference.throughput_per_s:
                notes.append(
                    f"{longer_name} is faster than {CHOICE_NAME} at "
                    f"{reference.throughput_per_s:.1f}/s in this run."
                )
            else:
                notes.append(
                    f"{longer_name} stays slower than {CHOICE_NAME} at "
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
            "Time an 800-step recovery after low-rank of the transformer floor choice."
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
        default=Path("experiments/runs/transformer-lowrank-choice-longer-recovery"),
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
    configs = build_lowrank_choice_longer_recovery_configurations(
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
                f"{row.name:<72} acc {row.accuracy:.4f}  "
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
        (args.publish / "transformer-lowrank-choice-longer-recovery.md").write_text(
            report
        )
    print(f"wrote {output}", flush=True)


def _write_partial(output: Path, finished: list[Measurement]) -> None:
    if not finished:
        return
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "results.csv", finished)
    (output / "failed.txt").write_text(f"wrote {len(finished)} finished rows\n")


if __name__ == "__main__":
    main()
