"""Time the transformer conversion grid under the shared quality floor."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from nef.bench.protocol import (
    Measurement,
    agreement_of,
    blas_thread_description,
    machine_description,
    one_blas_thread,
    summarize_latencies,
)
from nef.frontier.select import pareto_frontier, select_under_floor
from nef.train import split_train_validation
from nef.data.fashion_mnist import load_fashion_mnist
from nef.transformer.convert import TransformerConfiguration, build_configurations, prune_ffn
from nef.transformer.int8 import loss_and_accuracy_scaled, predict_scaled, stored_bytes_int8
from nef.transformer.model import (
    block_n_heads,
    count_parameters,
    dominant_flops,
    loss_and_accuracy,
    parameter_bytes,
    predict,
)
from nef.transformer.train import load_checkpoint

Array = np.ndarray


def measure_transformer(
    config: TransformerConfiguration,
    test_images: Array,
    test_labels: Array,
    baseline_predict,
    batch_size: int = 64,
    warmup: int = 20,
    repeats: int = 100,
) -> Measurement:
    if config.forward_path == "int8_scaled":
        if config.int8 is None:
            raise ValueError(f"{config.name} needs an int8 network for the scaled path")
        loss, accuracy = loss_and_accuracy_scaled(test_images, test_labels, config.int8)

        def predict_fn(images, _network=config.int8):
            return predict_scaled(images, _network)

        bytes_stored = stored_bytes_int8(config.int8)
    else:
        loss, accuracy = loss_and_accuracy(test_images, test_labels, config.params)

        def predict_fn(images, _params=config.params):
            return predict(images, _params)

        bytes_stored = parameter_bytes(config.params)

    agreement = agreement_of(predict_fn, baseline_predict, test_images)
    timed = np.ascontiguousarray(test_images[:batch_size])
    with one_blas_thread():
        for _ in range(warmup):
            predict_fn(timed)
        times = []
        for _ in range(repeats):
            started = time.perf_counter()
            predict_fn(timed)
            times.append(time.perf_counter() - started)
        threads = blas_thread_description()
    median, tail, throughput = summarize_latencies(times, batch_size)
    return Measurement(
        name=config.name,
        accuracy=accuracy,
        agreement=agreement,
        loss=loss,
        parameters=count_parameters(config.params),
        stored_bytes=bytes_stored,
        flops=dominant_flops(config.params),
        activation_bytes=0,
        latency_p50_s=median,
        latency_p95_s=tail,
        throughput_per_s=throughput,
        batch_size=batch_size,
        repeats=repeats,
        blas_threads=threads,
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
    frontier = {row.name for row in pareto_frontier(rows)}
    lines = [
        "# Transformer frontier",
        "",
        "This note times a tiny Fashion-MNIST patch transformer and its conversions under the same quality-floor rule as version 1.",
        "",
        "The architecture specification is `docs/specs/transformer.md`. Low-rank FFN rows follow `docs/specs/transformer-ffn-factors.md` (explicit thin factors). Scaled INT8 is `docs/specs/transformer-int8-scaled.md`. Head prune is `docs/specs/transformer-head-prune.md`. Head prune combined with FFN prune is `docs/specs/transformer-head-ffn-prune.md`. Quality is test accuracy relative to this transformer's own baseline, not the MLP's 0.8827.",
        "",
        "## Protocol",
        "",
        f"Hardware: {hardware if hardware.endswith('.') else hardware + '.'}",
        "",
        f"The frozen transformer scored test accuracy {baseline_accuracy:.4f}. The floor is {floor:.2f} of that, {required:.4f}.",
        "",
        f"Latency times one batch of {batch_size}. {warmup} warmups discarded, {repeats} timed. Throughput is timed examples over the sum of timed durations.",
        "",
        "## Results",
        "",
        "| Config | Acc | Agree | FLOPs | Bytes | p50 ms | /s | Frontier |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        mark = "yes" if row.name in frontier else ""
        lines.append(
            f"| {row.name} | {row.accuracy:.4f} | {row.agreement:.4f} | {row.flops} | "
            f"{row.stored_bytes} | {row.latency_p50_s * 1000:.3f} | "
            f"{row.throughput_per_s:.1f} | {mark} |"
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
    lines.extend(
        [
            "",
            "## Reading",
            "",
            "INT8 scaled stores int8 codes plus per-channel float scales. On this float64 NumPy CPU path it is an accounting and numerical check, not a latency win over dequant: both still multiply float activations. Explicit half-rank FFN factors cut theoretical FLOPs and bytes, but measured throughput stays near baseline. Dropping one head and recovering stops at 0.8626, just under the 0.8657 floor. Combining that head drop with FFN prune 30% is faster after recovery (3,852.4/s) and lands at the same 0.8626, still under the floor. Combining two dropped heads with FFN prune 30% recovers only to 0.8423. Structured FFN prune plus recovery remains the throughput winner under the floor.",
            "",
            "## Limitations",
            "",
            "Float64 NumPy on CPU, one batch size. Scaled INT8 accumulates in float64; it does not claim an integer GEMM. "
            "Low-rank FFN executes explicit thin factors with GELU only after the expand pair. "
            "Head prune keeps residual width 64 and head width 16. "
            "The MLP version-1 report is a separate measurement. "
            "The dual-kernel note `docs/report/transformer-pytorch-runtime.md` times this same grid, including the combination rows.",
            "",
        ]
    )
    return "\n".join(lines)


def write_csv(path: Path, rows: list[Measurement]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "name",
        "accuracy",
        "agreement",
        "flops",
        "stored_bytes",
        "latency_p50_s",
        "latency_p95_s",
        "throughput_per_s",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: getattr(row, field) for field in fields})


def _require_combined_shapes(baseline, configs: list[TransformerConfiguration]) -> None:
    """Fail the run if a combination row did not shrink both maps."""
    expected_ffn = prune_ffn(baseline, 0.3).blocks[0].ffn.weights[0].shape[0]
    for config in configs:
        if "ffn prune 30%" not in config.name or not config.name.startswith("head prune"):
            continue
        n_drop = 1 if config.name.startswith("head prune 1") else 2
        for block in config.params.blocks:
            if block_n_heads(block) != 4 - n_drop:
                raise SystemExit(f"{config.name} kept the wrong head count")
            if block.w_qkv.shape[0] == 192:
                raise SystemExit(f"{config.name} still has the baseline QKV width")
            if block.ffn.weights[0].shape[0] != expected_ffn:
                raise SystemExit(f"{config.name} FFN width is not the 30% prune width")
            if block.w_o.shape[0] != 64:
                raise SystemExit(f"{config.name} changed residual width")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark the transformer conversion grid.")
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
    parser.add_argument("--recovery-steps", type=int, default=400)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/runs/transformer-frontier"),
    )
    parser.add_argument("--publish", type=Path, default=None)
    args = parser.parse_args(argv)

    dataset = load_fashion_mnist(args.data_dir)
    trained = load_checkpoint(args.checkpoint)
    _loss, baseline_accuracy = loss_and_accuracy(
        dataset.test_images, dataset.test_labels, trained.params
    )
    if abs(baseline_accuracy - 0.8744) > 0.0001:
        raise SystemExit(
            f"transformer baseline accuracy {baseline_accuracy:.6f} is outside 0.8744 ± 0.0001"
        )

    train_x, train_y, _val_x, _val_y = split_train_validation(
        dataset.train_images, dataset.train_labels, validation_size=5_000
    )
    configs = build_configurations(
        trained.params, train_x, train_y, recovery_steps=args.recovery_steps
    )
    _require_combined_shapes(trained.params, configs)

    def baseline_predict(images, _params=trained.params):
        return predict(images, _params)

    finished: list[Measurement] = []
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
            f"{row.name:<40} acc {row.accuracy:.4f}  "
            f"{row.throughput_per_s:.1f}/s",
            flush=True,
        )

    hardware = f"{machine_description()}. Timed loop: {finished[0].blas_threads}."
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
        (args.publish / "transformer.md").write_text(report)
    print(f"wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
