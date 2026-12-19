"""Combine a block-0 head drop with a block-0 FFN prune."""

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
    RECOVERY_STEPS,
    TransformerConfiguration,
    prune_ffn,
    prune_ffn_block,
    prune_heads_block,
    recover,
)
from nef.transformer.model import (
    block_n_heads,
    dominant_flops,
    loss_and_accuracy,
    parameter_bytes,
    predict,
)
from nef.transformer.train import load_checkpoint

Array = np.ndarray

PUBLISHED_BASELINE_ACCURACY = 0.8744
PUBLISHED_BLOCK0_FFN_ACCURACY = 0.8529
PUBLISHED_BLOCK0_HEAD_ACCURACY = 0.8644
ACCURACY_TOLERANCE = 0.0001
EXPECTED_FLOPS = 2154688
EXPECTED_BYTES = 504224
COMBINED_NAME = "block 0 head prune 1 + block 0 ffn prune 30%"

ROW_NAMES = (
    "baseline",
    "ffn prune 30% + recover",
    "block 0 ffn prune 30%",
    "block 0 head prune 1 + recover",
    COMBINED_NAME,
    f"{COMBINED_NAME} + recover",
)


def combine_block0_head_and_block0_ffn(baseline):
    """Drop one block-0 head, then prune 30% of the block-0 FFN."""
    return prune_ffn_block(prune_heads_block(baseline, 0, 1), 0, 0.3)


def build_block0_head_block0_ffn_configurations(
    baseline,
    train_images: Array,
    train_labels: Array,
) -> list[TransformerConfiguration]:
    """The pinned rows for the block-0 same-block experiment."""
    if RECOVERY_STEPS != 400:
        raise SystemExit("recovery budget must stay 400")
    combined = combine_block0_head_and_block0_ffn(baseline)
    configs = [
        TransformerConfiguration("baseline", baseline),
        TransformerConfiguration(
            "ffn prune 30% + recover",
            recover(prune_ffn(baseline, 0.3), train_images, train_labels, steps=RECOVERY_STEPS),
        ),
        TransformerConfiguration(
            "block 0 ffn prune 30%",
            prune_ffn_block(baseline, 0, 0.3),
        ),
        TransformerConfiguration(
            "block 0 head prune 1 + recover",
            recover(
                prune_heads_block(baseline, 0, 1),
                train_images,
                train_labels,
                steps=RECOVERY_STEPS,
            ),
        ),
        TransformerConfiguration(COMBINED_NAME, combined),
        TransformerConfiguration(
            f"{COMBINED_NAME} + recover",
            recover(combined, train_images, train_labels, steps=RECOVERY_STEPS),
        ),
    ]
    require_block0_same_block_shapes(configs)
    return configs


def require_block0_same_block_shapes(configs: list[TransformerConfiguration]) -> None:
    names = [config.name for config in configs]
    if names != list(ROW_NAMES):
        raise SystemExit(f"block-0 same-block rows are {names}, expected {list(ROW_NAMES)}")
    for config in configs:
        if not config.name.startswith(COMBINED_NAME):
            continue
        block0, block1 = config.params.blocks
        if block_n_heads(block0) != 3 or block_n_heads(block1) != 4:
            raise SystemExit(f"{config.name} kept the wrong head counts")
        if block0.w_qkv.shape != (144, 64) or block0.w_o.shape != (64, 48):
            raise SystemExit(f"{config.name} did not shrink the block 0 attention maps")
        if block0.w_qkv.shape[0] == 192:
            raise SystemExit(f"{config.name} still has the baseline QKV width")
        if block1.w_qkv.shape != (192, 64) or block1.w_o.shape != (64, 64):
            raise SystemExit(f"{config.name} changed block 1 attention")
        if block0.w_o.shape[0] != 64 or block1.w_o.shape[0] != 64:
            raise SystemExit(f"{config.name} changed residual width")
        if block0.ffn.weights[0].shape[0] != 90:
            raise SystemExit(f"{config.name} block 0 FFN width is not 90")
        if block1.ffn.weights[0].shape[0] != 128:
            raise SystemExit(f"{config.name} changed the block 1 FFN width")
        if dominant_flops(config.params) != EXPECTED_FLOPS:
            raise SystemExit(f"{config.name} FLOPs are not {EXPECTED_FLOPS}")
        if parameter_bytes(config.params) != EXPECTED_BYTES:
            raise SystemExit(f"{config.name} bytes are not {EXPECTED_BYTES}")


def require_published_accuracies(rows: list[Measurement]) -> None:
    by_name = {row.name: row for row in rows}
    checks = (
        ("block 0 ffn prune 30%", PUBLISHED_BLOCK0_FFN_ACCURACY),
        ("block 0 head prune 1 + recover", PUBLISHED_BLOCK0_HEAD_ACCURACY),
    )
    for name, published in checks:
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
        "# Transformer block-0 head plus block-0 FFN prune",
        "",
        "Pruning 30% of the block-0 FFN scored 0.8529 and recovered to 0.8691. Dropping one head in block 0 recovered to 0.8644 and missed the floor. This note times those two cuts on the same block.",
        "",
        "The specification is `docs/specs/transformer-block0-head-block0-ffn.md`. The published transformer grid, the sensitivity notes, the 800-step notes, the block-0 mixed-site notes, and the block-1 same-block notes are unchanged. The floor is not lowered.",
        "",
        "## Protocol",
        "",
        f"Hardware: {hardware if hardware.endswith('.') else hardware + '.'}",
        "",
        f"The frozen transformer scored test accuracy {baseline_accuracy:.4f}. The floor is {floor:.2f} of that, {required:.4f}.",
        "",
        f"Recovery is {RECOVERY_STEPS} Adam steps, learning rate 0.001, batch 128, seed 0.",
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
            "NumPy float64 on CPU, one batch size. Recovery stayed at 400 steps. "
            "This run combines one head drop in block 0 with a 30% FFN prune in block 0. "
            "The 400-step transformer report, the sensitivity notes, the 800-step notes, "
            "the block-0 mixed-site notes, and the block-1 same-block notes are separate measurements.",
            "",
        ]
    )
    return "\n".join(lines)


def _reading(by_name: dict[str, Measurement], required: float) -> list[str]:
    notes: list[str] = []
    plain = by_name.get(COMBINED_NAME)
    recovered = by_name.get(f"{COMBINED_NAME} + recover")
    reference = by_name.get("ffn prune 30% + recover")
    block0 = by_name.get("block 0 ffn prune 30%")
    if plain is None or recovered is None:
        return notes
    plain_clear = "clears" if plain.accuracy + 1e-12 >= required else "misses"
    recovered_clear = "clears" if recovered.accuracy + 1e-12 >= required else "still misses"
    notes.append(
        f"{COMBINED_NAME} scored {plain.accuracy:.4f} at {plain.throughput_per_s:.1f}/s and {plain_clear} the floor. "
        f"After recovery it scored {recovered.accuracy:.4f} at {recovered.throughput_per_s:.1f}/s and {recovered_clear} the floor of {required:.4f}."
    )
    if block0 is not None:
        notes.append(
            f"block 0 ffn prune 30% scored {block0.accuracy:.4f} at {block0.throughput_per_s:.1f}/s."
        )
    for row in (plain, recovered):
        if reference is None or row.accuracy + 1e-12 < required:
            continue
        if row.throughput_per_s > reference.throughput_per_s:
            notes.append(
                f"{row.name} clears the floor at {row.throughput_per_s:.1f}/s, "
                f"faster than ffn prune 30% + recover at {reference.throughput_per_s:.1f}/s."
            )
        else:
            notes.append(
                f"{row.name} clears the floor at {row.throughput_per_s:.1f}/s, "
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
        description="Combine a block-0 head drop with a block-0 FFN prune."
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
        default=Path("experiments/runs/transformer-block0-head-block0-ffn"),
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
    print("building block-0 same-block rows", flush=True)
    configs = build_block0_head_block0_ffn_configurations(trained.params, train_x, train_y)

    def baseline_predict(images, _params=trained.params):
        return predict(images, _params)

    rows: list[Measurement] = []
    for config in configs:
        try:
            row = measure_transformer(
                config,
                dataset.test_images,
                dataset.test_labels,
                baseline_predict,
                batch_size=args.batch_size,
                warmup=args.warmup,
                repeats=args.repeats,
            )
        except Exception as error:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            write_csv(args.output_dir / "results.csv", rows)
            raise SystemExit(f"{config.name} failed after {len(rows)} rows: {error}") from error
        rows.append(row)
        print(
            f"{row.name:<56} acc {row.accuracy:.4f}  {row.throughput_per_s:.1f}/s",
            flush=True,
        )
    require_published_accuracies(rows)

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
        (args.publish / "transformer-block0-head-block0-ffn.md").write_text(report)
    print(f"wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
