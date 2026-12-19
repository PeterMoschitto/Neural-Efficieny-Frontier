"""Re-time two near-miss transformer rows after 800 recovery steps."""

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
    prune_ffn,
    prune_heads,
    prune_heads_and_ffn,
    recover,
)
from nef.transformer.model import block_n_heads, loss_and_accuracy, predict
from nef.transformer.train import load_checkpoint

Array = np.ndarray

PUBLISHED_BASELINE_ACCURACY = 0.8744
BASELINE_TOLERANCE = 0.0001
REFERENCE_RECOVERY_STEPS = 400
LONGER_RECOVERY_STEPS = 800

ROW_NAMES = (
    "baseline",
    "ffn prune 30% + recover",
    "head prune 1 + recover",
    "head prune 1 + recover 800",
    "head prune 1 + ffn prune 30% + recover",
    "head prune 1 + ffn prune 30% + recover 800",
)


def build_longer_recovery_configurations(
    baseline,
    train_images: Array,
    train_labels: Array,
) -> list[TransformerConfiguration]:
    """The pinned rows for the 800-step recovery experiment."""
    if REFERENCE_RECOVERY_STEPS != 400 or LONGER_RECOVERY_STEPS != 800:
        raise SystemExit("recovery budgets must stay 400 and 800")
    pruned = prune_ffn(baseline, 0.3)
    heads = prune_heads(baseline, 1)
    combined = prune_heads_and_ffn(baseline, 1, 0.3)
    configs = [
        TransformerConfiguration("baseline", baseline),
        TransformerConfiguration(
            "ffn prune 30% + recover",
            recover(pruned, train_images, train_labels, steps=REFERENCE_RECOVERY_STEPS),
        ),
        TransformerConfiguration(
            "head prune 1 + recover",
            recover(heads, train_images, train_labels, steps=REFERENCE_RECOVERY_STEPS),
        ),
        TransformerConfiguration(
            "head prune 1 + recover 800",
            recover(heads, train_images, train_labels, steps=LONGER_RECOVERY_STEPS),
        ),
        TransformerConfiguration(
            "head prune 1 + ffn prune 30% + recover",
            recover(combined, train_images, train_labels, steps=REFERENCE_RECOVERY_STEPS),
        ),
        TransformerConfiguration(
            "head prune 1 + ffn prune 30% + recover 800",
            recover(combined, train_images, train_labels, steps=LONGER_RECOVERY_STEPS),
        ),
    ]
    require_longer_recovery_shapes(baseline, configs)
    return configs


def require_longer_recovery_shapes(baseline, configs: list[TransformerConfiguration]) -> None:
    names = [config.name for config in configs]
    if names != list(ROW_NAMES):
        raise SystemExit(f"longer-recovery rows are {names}, expected {list(ROW_NAMES)}")
    expected_ffn = prune_ffn(baseline, 0.3).blocks[0].ffn.weights[0].shape[0]
    for config in configs:
        if not config.name.startswith("head prune 1"):
            continue
        combined = "ffn prune 30%" in config.name
        for block in config.params.blocks:
            if block_n_heads(block) != 3:
                raise SystemExit(f"{config.name} kept the wrong head count")
            if block.w_qkv.shape[0] == 192:
                raise SystemExit(f"{config.name} still has the baseline QKV width")
            if block.w_o.shape[0] != 64:
                raise SystemExit(f"{config.name} changed residual width")
            if combined and block.ffn.weights[0].shape[0] != expected_ffn:
                raise SystemExit(f"{config.name} FFN width is not the 30% prune width")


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
        "# Transformer longer recovery",
        "",
        "Two transformer conversions stopped at 0.8626 after 400 recovery steps, under the 0.8657 floor. This note times those conversions again after 800 Adam steps.",
        "",
        "The specification is `docs/specs/transformer-longer-recovery.md`. The published 400-step transformer grid is unchanged. The floor is not lowered.",
        "",
        "## Protocol",
        "",
        f"Hardware: {hardware if hardware.endswith('.') else hardware + '.'}",
        "",
        f"The frozen transformer scored test accuracy {baseline_accuracy:.4f}. The floor is {floor:.2f} of that, {required:.4f}.",
        "",
        f"Reference recovery is {REFERENCE_RECOVERY_STEPS} Adam steps. The longer budget is {LONGER_RECOVERY_STEPS} steps. Learning rate 0.001, batch 128, seed 0.",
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
            "NumPy float64 on CPU, one batch size. The longer budget is 800 steps only. "
            "The 400-step transformer report and the dual-kernel note are separate measurements. "
            "This run does not re-time the rest of the conversion grid.",
            "",
        ]
    )
    return "\n".join(lines)


def _reading(by_name: dict[str, Measurement], required: float) -> list[str]:
    notes: list[str] = []
    reference = by_name.get("ffn prune 30% + recover")
    for short, long in (
        ("head prune 1 + recover", "head prune 1 + recover 800"),
        (
            "head prune 1 + ffn prune 30% + recover",
            "head prune 1 + ffn prune 30% + recover 800",
        ),
    ):
        before = by_name.get(short)
        after = by_name.get(long)
        if before is None or after is None:
            continue
        cleared = "clears" if after.accuracy + 1e-12 >= required else "still misses"
        notes.append(
            f"{long} scored {after.accuracy:.4f} at {after.throughput_per_s:.1f}/s, "
            f"against {before.accuracy:.4f} after 400 steps. "
            f"The floor is {required:.4f}, so the 800-step row {cleared} the floor."
        )
        if reference is not None and after.accuracy + 1e-12 >= required:
            if after.throughput_per_s > reference.throughput_per_s:
                notes.append(
                    f"{long} is faster than the 400-step reference "
                    f"ffn prune 30% + recover at {reference.throughput_per_s:.1f}/s."
                )
            else:
                notes.append(
                    f"{long} clears the floor at {after.throughput_per_s:.1f}/s, "
                    f"slower than ffn prune 30% + recover at {reference.throughput_per_s:.1f}/s."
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
        description="Recover two near-miss transformer conversions for 800 steps."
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
        default=Path("experiments/runs/transformer-longer-recovery"),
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
    if abs(baseline_accuracy - PUBLISHED_BASELINE_ACCURACY) > BASELINE_TOLERANCE:
        raise SystemExit(
            f"transformer baseline accuracy {baseline_accuracy:.6f} is outside "
            f"{PUBLISHED_BASELINE_ACCURACY:.4f} ± {BASELINE_TOLERANCE}"
        )

    train_x, train_y, _val_x, _val_y = split_train_validation(
        dataset.train_images, dataset.train_labels, validation_size=5_000
    )
    configs = build_longer_recovery_configurations(trained.params, train_x, train_y)

    def baseline_predict(images, _params=trained.params):
        return predict(images, _params)

    rows: list[Measurement] = []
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
        rows.append(row)
        print(
            f"{row.name:<48} acc {row.accuracy:.4f}  {row.throughput_per_s:.1f}/s",
            flush=True,
        )

    hardware = f"{machine_description()}. Timed loop: {rows[0].blas_threads}."
    report = render_report(
        rows,
        baseline_accuracy=baseline_accuracy,
        floor=args.quality_floor,
        hardware=hardware,
        batch_size=args.batch_size,
        warmup=args.warmup,
        repeats=args.repeats,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "results.csv", rows)
    (args.output_dir / "report.md").write_text(report)
    if args.publish is not None:
        args.publish.mkdir(parents=True, exist_ok=True)
        (args.publish / "transformer-longer-recovery.md").write_text(report)
    print(f"wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
