"""INT8 of recovered factored rows that already clear the floor."""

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
    int8_dequant,
    low_rank_ffn,
    prune_ffn,
    recover,
)
from nef.transformer.ffn import assert_no_gelu_between_paired_factors
from nef.transformer.int8 import (
    dequantize_transformer,
    quantize_transformer,
    stored_bytes_int8,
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
PUBLISHED_CHOICE_ACCURACY = 0.8688
ACCURACY_TOLERANCE = 0.0001
REFERENCE_STEPS = 400
LONGER_STEPS = 800
CHOICE_NAME = "ffn prune 30% + recover"
CHOICE_FLOPS = 2147072
CHOICE_BYTES = 498160
CHOICE_FFN_WIDTH = 90

# name, published accuracy, flops, float bytes, expand width, rank
FACTORED = (
    ("ffn low-rank 0.5 + recover", 0.8667, 2199296, 512080, 128, 32),
    ("ffn prune 20% + low-rank 0.5 + recover", 0.8658, 2090496, 486080, 103, 32),
    (
        "ffn low-rank 0.5 of ffn prune 30% + recover + recover 800",
        0.8743,
        2033920,
        472560,
        90,
        32,
    ),
    (
        "ffn low-rank 0.25 of ffn prune 30% + recover + recover 800",
        0.8683,
        1698816,
        393200,
        90,
        16,
    ),
)

ROW_NAMES = (
    "baseline",
    CHOICE_NAME,
    *tuple(
        name
        for recovered, *_rest in FACTORED
        for name in (recovered, f"int8 of {recovered}", f"int8 scaled of {recovered}")
    ),
)

PUBLISHED_ACCURACIES = {
    CHOICE_NAME: PUBLISHED_CHOICE_ACCURACY,
    **{name: accuracy for name, accuracy, *_rest in FACTORED},
}


def _factored_params(baseline, train_images: Array, train_labels: Array, recovered_name: str):
    if recovered_name == "ffn low-rank 0.5 + recover":
        return recover(
            low_rank_ffn(baseline, 0.5),
            train_images,
            train_labels,
            steps=REFERENCE_STEPS,
        )
    if recovered_name == "ffn prune 20% + low-rank 0.5 + recover":
        return recover(
            low_rank_ffn(prune_ffn(baseline, 0.2), 0.5),
            train_images,
            train_labels,
            steps=REFERENCE_STEPS,
        )
    choice = recover(
        prune_ffn(baseline, 0.3),
        train_images,
        train_labels,
        steps=REFERENCE_STEPS,
    )
    if recovered_name == "ffn low-rank 0.5 of ffn prune 30% + recover + recover 800":
        return recover(
            low_rank_ffn(choice, 0.5),
            train_images,
            train_labels,
            steps=LONGER_STEPS,
        )
    if recovered_name == "ffn low-rank 0.25 of ffn prune 30% + recover + recover 800":
        return recover(
            low_rank_ffn(choice, 0.25),
            train_images,
            train_labels,
            steps=LONGER_STEPS,
        )
    raise SystemExit(f"unknown recovered factored row {recovered_name}")


def _int8_rows(recovered_name: str, recovered) -> list[TransformerConfiguration]:
    quantized = quantize_transformer(recovered)
    return [
        TransformerConfiguration(
            f"int8 of {recovered_name}",
            int8_dequant(recovered),
            forward_path="int8_dequant",
        ),
        TransformerConfiguration(
            f"int8 scaled of {recovered_name}",
            dequantize_transformer(quantized),
            forward_path="int8_scaled",
            int8=quantized,
        ),
    ]


def build_int8_factored_configurations(
    baseline,
    train_images: Array,
    train_labels: Array,
) -> list[TransformerConfiguration]:
    """The pinned rows for INT8 of the recovered factored nets."""
    if REFERENCE_STEPS != 400 or LONGER_STEPS != 800:
        raise SystemExit("recovery budgets must stay 400 and 800")
    choice = recover(
        prune_ffn(baseline, 0.3),
        train_images,
        train_labels,
        steps=REFERENCE_STEPS,
    )
    configs = [
        TransformerConfiguration("baseline", baseline),
        TransformerConfiguration(CHOICE_NAME, choice),
    ]
    for recovered_name, *_shape in FACTORED:
        recovered = _factored_params(baseline, train_images, train_labels, recovered_name)
        configs.append(TransformerConfiguration(recovered_name, recovered))
        configs.extend(_int8_rows(recovered_name, recovered))
    require_int8_factored_shapes(configs)
    return configs


def require_int8_factored_shapes(configs: list[TransformerConfiguration]) -> None:
    names = [config.name for config in configs]
    if names != list(ROW_NAMES):
        raise SystemExit(f"INT8 factored rows are {names}, expected {list(ROW_NAMES)}")
    by_name = {config.name: config for config in configs}
    _require_choice_shapes(by_name[CHOICE_NAME])
    for recovered_name, _accuracy, flops, float_bytes, width, rank in FACTORED:
        for name in (
            recovered_name,
            f"int8 of {recovered_name}",
            f"int8 scaled of {recovered_name}",
        ):
            _require_factored_shapes(
                by_name[name],
                width=width,
                rank=rank,
                flops=flops,
                float_bytes=float_bytes,
            )


def _require_choice_shapes(config: TransformerConfiguration) -> None:
    for index, block in enumerate(config.params.blocks):
        if len(block.ffn.weights) != 2 or block.ffn.is_factored:
            raise SystemExit(f"{config.name} block {index} is not a dense two-map FFN")
        if block.w_o.shape[0] != 64:
            raise SystemExit(f"{config.name} changed residual width")
        if block_n_heads(block) != 4:
            raise SystemExit(f"{config.name} block {index} is not 4 heads")
        if block.ffn.weights[0].shape[0] != CHOICE_FFN_WIDTH:
            raise SystemExit(
                f"{config.name} block {index} FFN width is not {CHOICE_FFN_WIDTH}"
            )
    if dominant_flops(config.params) != CHOICE_FLOPS:
        raise SystemExit(f"{config.name} FLOPs are not {CHOICE_FLOPS}")
    if parameter_bytes(config.params) != CHOICE_BYTES:
        raise SystemExit(f"{config.name} float bytes are not {CHOICE_BYTES}")


def _require_factored_shapes(
    config: TransformerConfiguration,
    *,
    width: int,
    rank: int,
    flops: int,
    float_bytes: int,
) -> None:
    for index, block in enumerate(config.params.blocks):
        if len(block.ffn.weights) != 4 or not block.ffn.is_factored:
            raise SystemExit(f"{config.name} block {index} is not a four-map factored FFN")
        assert_no_gelu_between_paired_factors(block.ffn)
        if block.w_o.shape[0] != 64:
            raise SystemExit(f"{config.name} changed residual width")
        if block_n_heads(block) != 4:
            raise SystemExit(f"{config.name} block {index} is not 4 heads")
        if block.ffn.expand_out != width:
            raise SystemExit(
                f"{config.name} block {index} expand width is not {width}"
            )
        if block.ffn.weights[0].shape[0] != rank:
            raise SystemExit(f"{config.name} block {index} rank is not {rank}")
    if dominant_flops(config.params) != flops:
        raise SystemExit(f"{config.name} FLOPs are not {flops}")
    if config.forward_path == "int8_scaled":
        if config.int8 is None:
            raise SystemExit(f"{config.name} is missing INT8 weights")
        stored = stored_bytes_int8(config.int8)
        if stored >= float_bytes:
            raise SystemExit(
                f"{config.name} stored bytes {stored} are not below {float_bytes}"
            )
        for layer in (
            config.int8.patch,
            config.int8.classifier,
            *(block.qkv for block in config.int8.blocks),
            *(block.out for block in config.int8.blocks),
            *(layer for block in config.int8.blocks for layer in block.ffn_maps),
        ):
            if layer.codes.dtype != np.int8:
                raise SystemExit(f"{config.name} stored float-expanded weights")
        if any(len(block.ffn_maps) != 4 for block in config.int8.blocks):
            raise SystemExit(f"{config.name} quantized FFN is not four maps")
    elif parameter_bytes(config.params) != float_bytes:
        raise SystemExit(f"{config.name} float bytes are not {float_bytes}")


def require_published_accuracies(rows: list[Measurement]) -> None:
    by_name = {row.name: row for row in rows}
    for name, published in PUBLISHED_ACCURACIES.items():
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
        "# Transformer INT8 of factored rows",
        "",
        "INT8 of the dense recovered rows that clear the floor is already measured. This note quantizes the recovered factored nets whose published recovered accuracy already clears 0.8657. Each thin factor is quantized. The dequant path keeps the four FFN maps.",
        "",
        "The specification is `docs/specs/transformer-int8-factored.md`. The published transformer report, the low-rank notes, and the earlier INT8 notes are unchanged. The floor is not lowered.",
        "",
        "## Protocol",
        "",
        f"Hardware: {hardware if hardware.endswith('.') else hardware + '.'}",
        "",
        f"The frozen transformer scored test accuracy {baseline_accuracy:.4f}. The floor is {floor:.2f} of that, {required:.4f}.",
        "",
        "Each factored net is rebuilt with the recovery budget that first published its recovered accuracy. The 800-step post-factor rows recover 400 steps after the prune, then 800 steps after factoring. Learning rate 0.001, batch 128, seed 0. No recovery runs after quantization.",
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
            "NumPy float64 on CPU, one batch size. Scaled INT8 accumulates in float64; "
            "it does not claim an integer GEMM. This run quantizes recovered factored "
            "nets that already clear the floor. The published transformer report and "
            "the earlier INT8 notes are separate measurements.",
            "",
        ]
    )
    return "\n".join(lines)


def _reading(by_name: dict[str, Measurement], required: float) -> list[str]:
    notes: list[str] = []
    reference = by_name.get(CHOICE_NAME)
    for recovered_name, *_rest in FACTORED:
        recovered = by_name.get(recovered_name)
        if recovered is not None:
            cleared = "clears" if recovered.accuracy + 1e-12 >= required else "misses"
            notes.append(
                f"{recovered_name} scored {recovered.accuracy:.4f} at "
                f"{recovered.throughput_per_s:.1f}/s. "
                f"The floor is {required:.4f}, so the row {cleared} the floor."
            )
        for prefix in ("int8 of ", "int8 scaled of "):
            name = f"{prefix}{recovered_name}"
            row = by_name.get(name)
            if row is None:
                continue
            cleared = "clears" if row.accuracy + 1e-12 >= required else "misses"
            notes.append(
                f"{name} scored {row.accuracy:.4f} at {row.throughput_per_s:.1f}/s "
                f"with {row.stored_bytes} stored bytes. "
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
        description="Time INT8 of recovered factored transformer rows."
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
        default=Path("experiments/runs/transformer-int8-factored"),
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
    print("building INT8 factored rows", flush=True)
    configs = build_int8_factored_configurations(trained.params, train_x, train_y)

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
        (args.publish / "transformer-int8-factored.md").write_text(report)
    print(f"wrote {output}", flush=True)


def _write_partial(output: Path, finished: list[Measurement]) -> None:
    if not finished:
        return
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "results.csv", finished)
    (output / "failed.txt").write_text(f"wrote {len(finished)} finished rows\n")


if __name__ == "__main__":
    main()
