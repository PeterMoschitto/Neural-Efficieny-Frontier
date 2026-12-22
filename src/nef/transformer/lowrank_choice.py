"""Low-rank of the transformer floor choice ``ffn prune 30% + recover``."""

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
from nef.transformer.model import (
    dominant_flops,
    loss_and_accuracy,
    parameter_bytes,
    predict,
)
from nef.transformer.train import load_checkpoint

Array = np.ndarray

PUBLISHED_BASELINE_ACCURACY = 0.8744
PUBLISHED_CHOICE_ACCURACY = 0.8688
ACCURACY_TOLERANCE = 0.0001
RECOVERY_STEPS = 400
EXPECTED_CHOICE_FLOPS = 2147072
EXPECTED_CHOICE_BYTES = 498160
EXPECTED_FFN_WIDTH = 90
EXPECTED_LOWRANK_05_FLOPS = 2033920
EXPECTED_LOWRANK_05_BYTES = 472560
EXPECTED_LOWRANK_05_RANK = 32
EXPECTED_LOWRANK_025_FLOPS = 1698816
EXPECTED_LOWRANK_025_BYTES = 393200
EXPECTED_LOWRANK_025_RANK = 16
CHOICE_NAME = "ffn prune 30% + recover"
LOWRANK_05_NAME = "ffn low-rank 0.5 of ffn prune 30% + recover"
LOWRANK_025_NAME = "ffn low-rank 0.25 of ffn prune 30% + recover"

ROW_NAMES = (
    "baseline",
    CHOICE_NAME,
    LOWRANK_05_NAME,
    LOWRANK_025_NAME,
)

_LOWRANK_EXPECTATIONS = {
    LOWRANK_05_NAME: (
        EXPECTED_LOWRANK_05_FLOPS,
        EXPECTED_LOWRANK_05_BYTES,
        EXPECTED_LOWRANK_05_RANK,
    ),
    LOWRANK_025_NAME: (
        EXPECTED_LOWRANK_025_FLOPS,
        EXPECTED_LOWRANK_025_BYTES,
        EXPECTED_LOWRANK_025_RANK,
    ),
}


def build_lowrank_choice_configurations(
    baseline,
    train_images: Array,
    train_labels: Array,
) -> list[TransformerConfiguration]:
    """The pinned rows for low-rank of the floor choice."""
    if RECOVERY_STEPS != 400:
        raise SystemExit("recovery budget must stay 400")
    recovered = recover(
        prune_ffn(baseline, 0.3),
        train_images,
        train_labels,
        steps=RECOVERY_STEPS,
    )
    configs = [
        TransformerConfiguration("baseline", baseline),
        TransformerConfiguration(CHOICE_NAME, recovered),
        TransformerConfiguration(LOWRANK_05_NAME, low_rank_ffn(recovered, 0.5)),
        TransformerConfiguration(LOWRANK_025_NAME, low_rank_ffn(recovered, 0.25)),
    ]
    require_lowrank_choice_shapes(configs)
    return configs


def require_lowrank_choice_shapes(configs: list[TransformerConfiguration]) -> None:
    names = [config.name for config in configs]
    if names != list(ROW_NAMES):
        raise SystemExit(f"lowrank-choice rows are {names}, expected {list(ROW_NAMES)}")
    for config in configs:
        if config.name == "baseline":
            continue
        if config.name == CHOICE_NAME:
            _require_choice_shapes(config)
        else:
            _require_lowrank_shapes(config)


def _require_choice_shapes(config: TransformerConfiguration) -> None:
    for index, block in enumerate(config.params.blocks):
        if block.w_o.shape[0] != 64:
            raise SystemExit(f"{config.name} changed residual width")
        if len(block.ffn.weights) != 2:
            raise SystemExit(f"{config.name} block {index} is not a dense FFN")
        if block.ffn.weights[0].shape[0] != EXPECTED_FFN_WIDTH:
            raise SystemExit(
                f"{config.name} block {index} FFN width is not {EXPECTED_FFN_WIDTH}"
            )
    if dominant_flops(config.params) != EXPECTED_CHOICE_FLOPS:
        raise SystemExit(f"{config.name} FLOPs are not {EXPECTED_CHOICE_FLOPS}")
    if parameter_bytes(config.params) != EXPECTED_CHOICE_BYTES:
        raise SystemExit(f"{config.name} float bytes are not {EXPECTED_CHOICE_BYTES}")


def _require_lowrank_shapes(config: TransformerConfiguration) -> None:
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
    accuracy = by_name[CHOICE_NAME].accuracy
    if abs(accuracy - PUBLISHED_CHOICE_ACCURACY) > ACCURACY_TOLERANCE:
        raise SystemExit(
            f"{CHOICE_NAME} accuracy {accuracy:.6f} is outside "
            f"{PUBLISHED_CHOICE_ACCURACY:.4f} ± {ACCURACY_TOLERANCE}"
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
        "# Transformer low-rank of the floor choice",
        "",
        "The published transformer grid chooses `ffn prune 30% + recover` under the 0.8657 floor. That grid timed explicit FFN factors on the dense baseline and on a prune-20% net. This note times explicit factors of the floor choice itself.",
        "",
        "The specification is `docs/specs/transformer-lowrank-choice.md`. The published transformer report and the earlier low-rank notes are unchanged. The floor is not lowered.",
        "",
        "## Protocol",
        "",
        f"Hardware: {hardware if hardware.endswith('.') else hardware + '.'}",
        "",
        f"The frozen transformer scored test accuracy {baseline_accuracy:.4f}. The floor is {floor:.2f} of that, {required:.4f}.",
        "",
        f"Recovery is {RECOVERY_STEPS} Adam steps before factoring. Learning rate 0.001, batch 128, seed 0. No recovery runs after factoring.",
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
            "NumPy float64 on CPU, one batch size. Factors come from truncated SVD of "
            "the recovered float weights; this run does not recover after factoring. "
            "This run factors only the floor choice. The published transformer report "
            "and the earlier low-rank notes are separate measurements.",
            "",
        ]
    )
    return "\n".join(lines)


def _reading(by_name: dict[str, Measurement], required: float) -> list[str]:
    notes: list[str] = []
    reference = by_name.get(CHOICE_NAME)
    for name in (LOWRANK_05_NAME, LOWRANK_025_NAME):
        row = by_name.get(name)
        if row is None:
            continue
        cleared = "clears" if row.accuracy + 1e-12 >= required else "misses"
        notes.append(
            f"{name} scored {row.accuracy:.4f} at {row.throughput_per_s:.1f}/s "
            f"with {row.flops} FLOPs and {row.stored_bytes} stored bytes. "
            f"The floor is {required:.4f}, so the row {cleared} the floor."
        )
        if reference is not None and row.accuracy + 1e-12 >= required:
            if row.throughput_per_s > reference.throughput_per_s:
                notes.append(
                    f"{name} is faster than {CHOICE_NAME} at "
                    f"{reference.throughput_per_s:.1f}/s in this run."
                )
            else:
                notes.append(
                    f"{name} stays slower than {CHOICE_NAME} at "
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
            "Time low-rank of the transformer floor choice ffn prune 30% + recover."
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
        default=Path("experiments/runs/transformer-lowrank-choice"),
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
    configs = build_lowrank_choice_configurations(trained.params, train_x, train_y)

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
                f"{row.name:<52} acc {row.accuracy:.4f}  "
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
        (args.publish / "transformer-lowrank-choice.md").write_text(report)
    print(f"wrote {output}", flush=True)


def _write_partial(output: Path, finished: list[Measurement]) -> None:
    if not finished:
        return
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "results.csv", finished)
    (output / "failed.txt").write_text(f"wrote {len(finished)} finished rows\n")


if __name__ == "__main__":
    main()
