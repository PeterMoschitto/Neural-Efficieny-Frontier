"""Shrink one transformer site at a time and label each pair against the floor."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nef.bench.protocol import Measurement, machine_description
from nef.data.fashion_mnist import load_fashion_mnist
from nef.train import split_train_validation
from nef.transformer.bench import measure_transformer
from nef.transformer.convert import (
    RECOVERY_STEPS,
    TransformerConfiguration,
    prune_ffn_block,
    prune_heads_block,
    recover,
)
from nef.transformer.model import (
    D_HEAD,
    D_MODEL,
    block_n_heads,
    dominant_flops,
    loss_and_accuracy,
    parameter_bytes,
    predict,
)
from nef.transformer.train import load_checkpoint

Array = np.ndarray

PUBLISHED_BASELINE_ACCURACY = 0.8744
BASELINE_TOLERANCE = 0.0001
FFN_FRACTIONS = (0.1, 0.2, 0.3)
KEPT_FFN_WIDTH = {0.1: 116, 0.2: 103, 0.3: 90}
EXPECTED_COUNTS = {
    "ffn": {
        0.1: (2425600, 564208),
        0.2: (2369024, 550792),
        0.3: (2312448, 537376),
    },
    "head": (2320064, 543440),
}


@dataclass(frozen=True)
class Spec:
    """One row of the one-site grid, before it is measured."""

    name: str
    block_index: int | None
    site: str
    method: str
    fraction: float
    recover: bool


def specification_rows() -> list[Spec]:
    """Return the baseline and the sixteen one-site rows, in the pinned order."""
    rows = [Spec("baseline", None, "baseline", "baseline", 0.0, False)]
    for block_index in (0, 1):
        for fraction in FFN_FRACTIONS:
            base = f"block {block_index} ffn prune {fraction:.0%}"
            rows.append(Spec(base, block_index, f"block {block_index} ffn", "ffn", fraction, False))
            rows.append(
                Spec(
                    f"{base} + recover",
                    block_index,
                    f"block {block_index} ffn",
                    "ffn",
                    fraction,
                    True,
                )
            )
    for block_index in (0, 1):
        base = f"block {block_index} head prune 1"
        rows.append(Spec(base, block_index, f"block {block_index} heads", "head", 1.0, False))
        rows.append(
            Spec(
                f"{base} + recover",
                block_index,
                f"block {block_index} heads",
                "head",
                1.0,
                True,
            )
        )
    return rows


ROW_NAMES = tuple(spec.name for spec in specification_rows())


def convert_site(baseline, spec: Spec):
    """Apply one unrecovered conversion. Recovery is a separate call."""
    if spec.method == "baseline":
        return baseline
    if spec.block_index is None:
        raise ValueError(f"{spec.name} has no block")
    if spec.method == "ffn":
        return prune_ffn_block(baseline, spec.block_index, spec.fraction)
    if spec.method == "head":
        return prune_heads_block(baseline, spec.block_index, 1)
    raise ValueError(f"unknown method {spec.method}")


def tolerance_label(plain: float, recovered: float, required: float) -> str:
    """Return high, medium, or low for one site pair."""
    if plain + 1e-12 >= required:
        return "high"
    if recovered + 1e-12 >= required:
        return "medium"
    return "low"


def require_sensitivity_shapes(baseline, configs: list[TransformerConfiguration]) -> None:
    names = [config.name for config in configs]
    if names != list(ROW_NAMES):
        raise SystemExit(f"sensitivity rows are {names}, expected {list(ROW_NAMES)}")
    if baseline.blocks[0].ffn.weights[0].shape[0] != 128:
        raise SystemExit("sensitivity expects the baseline FFN width 128")
    for config in configs:
        require_one_shape(config)


def require_one_shape(config: TransformerConfiguration) -> None:
    specs = {spec.name: spec for spec in specification_rows()}
    if config.name not in specs:
        raise SystemExit(f"{config.name} is not a sensitivity row")
    spec = specs[config.name]
    _require_residual(config)
    if spec.method == "baseline":
        if dominant_flops(config.params) != 2477824 or parameter_bytes(config.params) != 576592:
            raise SystemExit("baseline counts do not match the pinned transformer")
        return
    assert spec.block_index is not None
    other = 1 - spec.block_index
    if spec.method == "ffn":
        kept = kept_ffn_width(spec.fraction)
        pruned_width = config.params.blocks[spec.block_index].ffn.weights[0].shape[0]
        other_width = config.params.blocks[other].ffn.weights[0].shape[0]
        if pruned_width != kept or other_width != 128:
            raise SystemExit(
                f"{config.name} FFN widths are {pruned_width} and {other_width}, "
                f"expected {kept} and 128"
            )
        if any(block_n_heads(block) != 4 for block in config.params.blocks):
            raise SystemExit(f"{config.name} changed a head count")
        expected_flops, expected_bytes = EXPECTED_COUNTS["ffn"][spec.fraction]
    else:
        heads = [block_n_heads(block) for block in config.params.blocks]
        expected_heads = [4, 4]
        expected_heads[spec.block_index] = 3
        if heads != expected_heads:
            raise SystemExit(f"{config.name} head counts are {heads}, expected {expected_heads}")
        pruned = config.params.blocks[spec.block_index]
        untouched = config.params.blocks[other]
        if pruned.w_qkv.shape != (144, 64) or pruned.w_o.shape != (64, 48):
            raise SystemExit(f"{config.name} did not shrink the pruned attention maps")
        if untouched.w_qkv.shape != (192, 64) or untouched.w_o.shape != (64, 64):
            raise SystemExit(f"{config.name} changed the untouched attention maps")
        if any(block.ffn.weights[0].shape[0] != 128 for block in config.params.blocks):
            raise SystemExit(f"{config.name} changed an FFN width")
        expected_flops, expected_bytes = EXPECTED_COUNTS["head"]
    if dominant_flops(config.params) != expected_flops:
        raise SystemExit(f"{config.name} FLOPs are not {expected_flops}")
    if parameter_bytes(config.params) != expected_bytes:
        raise SystemExit(f"{config.name} bytes are not {expected_bytes}")


def kept_ffn_width(fraction: float) -> int:
    return KEPT_FFN_WIDTH[fraction]


def _require_residual(config: TransformerConfiguration) -> None:
    for block in config.params.blocks:
        if block.w_o.shape[0] != D_MODEL:
            raise SystemExit(f"{config.name} changed residual width")
        heads = block_n_heads(block)
        if block.w_o.shape[1] != heads * D_HEAD:
            raise SystemExit(f"{config.name} changed head width")


def build_sensitivity_configurations(
    baseline,
    train_images: Array,
    train_labels: Array,
    recovery_steps: int = RECOVERY_STEPS,
) -> list[TransformerConfiguration]:
    """Copy the baseline into the one-site grid. The baseline arrays are not modified."""
    if recovery_steps != RECOVERY_STEPS:
        raise SystemExit(f"recovery budget must stay {RECOVERY_STEPS}")
    configs: list[TransformerConfiguration] = []
    plain: dict[str, object] = {}
    for spec in specification_rows():
        if not spec.recover:
            converted = convert_site(baseline, spec)
            plain[spec.name] = converted
            configs.append(TransformerConfiguration(spec.name, converted))
            continue
        source_name = spec.name.removesuffix(" + recover")
        recovered = recover(
            plain[source_name], train_images, train_labels, steps=recovery_steps
        )
        configs.append(TransformerConfiguration(spec.name, recovered))
    require_sensitivity_shapes(baseline, configs)
    return configs


def assign_labels(
    rows: list[Measurement], required_accuracy: float
) -> dict[str, str]:
    by_name = {row.name: row for row in rows}
    labels: dict[str, str] = {}
    for spec in specification_rows():
        if spec.method == "baseline" or spec.recover:
            continue
        recovered_name = f"{spec.name} + recover"
        labels[spec.name] = tolerance_label(
            by_name[spec.name].accuracy,
            by_name[recovered_name].accuracy,
            required_accuracy,
        )
        labels[recovered_name] = labels[spec.name]
    return labels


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
    labels = assign_labels(rows, required)
    lines = [
        "# Transformer sensitivity",
        "",
        "Which single site of the frozen patch transformer can shrink and still clear the 0.8657 floor?",
        "",
        "The specification is `docs/specs/transformer-sensitivity.md`. Each converted row changes one block. The published transformer grid, which cuts both blocks together, is unchanged.",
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
        "A pair is **high** when the unrecovered row clears the floor, **medium** when only the recovered row does, and **low** when the recovered row still misses.",
        "",
        "## Results",
        "",
        "| Config | Acc | Agree | FLOPs | Bytes | p50 ms | /s | Label |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        label = labels.get(row.name, "")
        lines.append(
            f"| {row.name} | {row.accuracy:.4f} | {row.agreement:.4f} | {row.flops} | "
            f"{row.stored_bytes} | {row.latency_p50_s * 1000:.3f} | "
            f"{row.throughput_per_s:.1f} | {label} |"
        )
    lines.extend(["", "## Reading", ""])
    lines.extend(_reading(rows, labels, required))
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "NumPy float64 on CPU, one batch size. This grid changes one FFN or the heads of one block. "
            "It does not re-time the both-blocks transformer frontier, and it does not use an 800-step recovery. "
            "A smaller site is not treated as a faster program until it is timed. "
            "The published transformer choice stays in `docs/report/transformer.md`.",
            "",
        ]
    )
    return "\n".join(lines)


def _reading(rows: list[Measurement], labels: dict[str, str], required: float) -> list[str]:
    by_name = {row.name: row for row in rows}
    notes: list[str] = []
    block1_30 = by_name["block 1 ffn prune 30%"]
    block0_30 = by_name["block 0 ffn prune 30%"]
    block0_30_recovered = by_name["block 0 ffn prune 30% + recover"]
    head0 = by_name["block 0 head prune 1 + recover"]
    head1 = by_name["block 1 head prune 1 + recover"]
    notes.append(
        f"block 1 ffn prune 30% scored {block1_30.accuracy:.4f} with no recovery "
        f"and is {labels['block 1 ffn prune 30%']}. "
        f"block 0 ffn prune 30% scored {block0_30.accuracy:.4f} and "
        f"{block0_30_recovered.accuracy:.4f} after recovery, so that pair is "
        f"{labels['block 0 ffn prune 30%']}."
    )
    notes.append(
        f"block 0 head prune 1 recovered to {head0.accuracy:.4f}. "
        f"The floor is {required:.4f}, so that pair is {labels['block 0 head prune 1']}. "
        f"block 1 head prune 1 recovered to {head1.accuracy:.4f} and is "
        f"{labels['block 1 head prune 1']}."
    )
    notes.append(
        "A one-site cut that clears the floor is not a new frontier choice. "
        "The published both-blocks table stays in docs/report/transformer.md."
    )
    for spec in specification_rows():
        if spec.method == "baseline" or spec.recover:
            continue
        plain = by_name[spec.name]
        recovered = by_name[f"{spec.name} + recover"]
        notes.append(
            f"{spec.name} scored {plain.accuracy:.4f} and {recovered.accuracy:.4f} after recovery. "
            f"The pair is {labels[spec.name]}."
        )
    return notes


def write_csv(path: Path, rows: list[Measurement], labels: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "name",
        "accuracy",
        "agreement",
        "flops",
        "stored_bytes",
        "latency_p50_s",
        "throughput_per_s",
        "label",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "name": row.name,
                    "accuracy": row.accuracy,
                    "agreement": row.agreement,
                    "flops": row.flops,
                    "stored_bytes": row.stored_bytes,
                    "latency_p50_s": row.latency_p50_s,
                    "throughput_per_s": row.throughput_per_s,
                    "label": labels.get(row.name, ""),
                }
            )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Shrink one transformer site at a time and label the result."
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
        default=Path("experiments/runs/transformer-sensitivity"),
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
    before = trained.params.blocks[0].w_qkv.copy()
    if not np.array_equal(before, trained.params.blocks[0].w_qkv):
        raise SystemExit("sensitivity modified the frozen checkpoint arrays")

    def baseline_predict(images, _params=trained.params):
        return predict(images, _params)

    rows: list[Measurement] = []
    built: list[TransformerConfiguration] = []
    plain: dict[str, object] = {}
    for spec in specification_rows():
        try:
            if not spec.recover:
                converted = convert_site(trained.params, spec)
                plain[spec.name] = converted
            else:
                source = plain[spec.name.removesuffix(" + recover")]
                print(f"recovering {spec.name}", flush=True)
                converted = recover(source, train_x, train_y, steps=RECOVERY_STEPS)
            config = TransformerConfiguration(spec.name, converted)
            built.append(config)
            require_one_shape(config)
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
            write_csv(args.output_dir / "results.csv", rows, {})
            raise SystemExit(f"{spec.name} failed after {len(rows)} rows: {error}") from error
        rows.append(row)
        print(
            f"{row.name:<40} acc {row.accuracy:.4f}  {row.throughput_per_s:.1f}/s",
            flush=True,
        )
    require_sensitivity_shapes(trained.params, built)
    if not np.array_equal(before, trained.params.blocks[0].w_qkv):
        raise SystemExit("sensitivity modified the frozen checkpoint arrays")

    required = args.quality_floor * baseline_accuracy
    labels = assign_labels(rows, required)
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
    write_csv(args.output_dir / "results.csv", rows, labels)
    (args.output_dir / "report.md").write_text(report)
    if args.publish is not None:
        args.publish.mkdir(parents=True, exist_ok=True)
        (args.publish / "transformer-sensitivity.md").write_text(report)
    print(f"wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
