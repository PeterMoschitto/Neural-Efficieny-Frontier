"""Time the published transformer grid under NumPy and PyTorch."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from nef.bench.protocol import (
    Measurement,
    agreement_of,
    blas_thread_description,
    loss_and_accuracy_of,
    machine_description,
    one_blas_thread,
    summarize_latencies,
)
from nef.data.fashion_mnist import load_fashion_mnist
from nef.frontier.select import select_under_floor
from nef.train import split_train_validation
from nef.transformer.convert import TransformerConfiguration, build_configurations, prune_ffn
from nef.transformer.int8 import predict_scaled, stored_bytes_int8
from nef.transformer.model import (
    block_n_heads,
    count_parameters,
    dominant_flops,
    loss_and_accuracy,
    parameter_bytes,
    predict,
)
from nef.transformer.torch_forward import predict_configuration_torch
from nef.transformer.train import load_checkpoint

Array = np.ndarray

ACCURACY_MATCH = 1e-12
PUBLISHED_BASELINE_ACCURACY = 0.8744
BASELINE_TOLERANCE = 0.0001


class AccuracyMismatch(RuntimeError):
    """NumPy and PyTorch disagreed on test accuracy for one configuration."""


class BaselineMismatch(RuntimeError):
    """The checkpoint's test accuracy is not the published transformer baseline."""


COMBINATION_ROWS = (
    "head prune 1 + ffn prune 30%",
    "head prune 1 + ffn prune 30% + recover",
    "head prune 2 + ffn prune 30%",
    "head prune 2 + ffn prune 30% + recover",
)


def require_combination_grid(baseline, configs: list[TransformerConfiguration]) -> None:
    """Fail if the published combination rows are missing or the wrong shape."""
    by_name = {config.name: config for config in configs}
    missing = [name for name in COMBINATION_ROWS if name not in by_name]
    if missing:
        raise SystemExit("combination grid is missing: " + ", ".join(missing))
    expected_ffn = prune_ffn(baseline, 0.3).blocks[0].ffn.weights[0].shape[0]
    for name in COMBINATION_ROWS:
        config = by_name[name]
        n_drop = 1 if name.startswith("head prune 1") else 2
        for block in config.params.blocks:
            if block_n_heads(block) != 4 - n_drop:
                raise SystemExit(f"{name} kept the wrong head count")
            if block.w_qkv.shape[0] == 192:
                raise SystemExit(f"{name} still has the baseline QKV width")
            if block.ffn.weights[0].shape[0] != expected_ffn:
                raise SystemExit(f"{name} FFN width is not the 30% prune width")
            if block.w_o.shape[0] != 64:
                raise SystemExit(f"{name} changed residual width")


@dataclass(frozen=True)
class DualMeasurement:
    """One transformer configuration timed under both runtimes."""

    name: str
    parameters: int
    stored_bytes: int
    flops: int
    numpy: Measurement
    torch: Measurement


def require_published_baseline(accuracy: float) -> None:
    if abs(accuracy - PUBLISHED_BASELINE_ACCURACY) > BASELINE_TOLERANCE:
        raise BaselineMismatch(
            f"transformer baseline accuracy {accuracy:.6f} is outside "
            f"{PUBLISHED_BASELINE_ACCURACY:.4f} ± {BASELINE_TOLERANCE}"
        )


def numpy_predict(config: TransformerConfiguration):
    if config.forward_path == "int8_scaled":
        if config.int8 is None:
            raise ValueError(f"{config.name} needs an int8 network for the scaled path")

        def predict_fn(images, _network=config.int8):
            return predict_scaled(images, _network)

        return predict_fn

    def predict_fn(images, _params=config.params):
        return predict(images, _params)

    return predict_fn


def stored_bytes(config: TransformerConfiguration) -> int:
    if config.forward_path == "int8_scaled":
        if config.int8 is None:
            raise ValueError(f"{config.name} needs an int8 network for the scaled path")
        return stored_bytes_int8(config.int8)
    return parameter_bytes(config.params)


def measure_dual(
    config: TransformerConfiguration,
    test_images: Array,
    test_labels: Array,
    baseline,
    batch_size: int = 64,
    warmup: int = 20,
    repeats: int = 100,
) -> DualMeasurement:
    """Score and time one configuration under NumPy, then under PyTorch."""
    numpy_fn = numpy_predict(config)
    torch_fn = predict_configuration_torch(config)
    numpy_loss, numpy_accuracy = loss_and_accuracy_of(numpy_fn, test_images, test_labels)
    torch_loss, torch_accuracy = loss_and_accuracy_of(torch_fn, test_images, test_labels)
    if abs(numpy_accuracy - torch_accuracy) > ACCURACY_MATCH:
        raise AccuracyMismatch(
            f"{config.name}: NumPy accuracy {numpy_accuracy:.12f} and "
            f"PyTorch accuracy {torch_accuracy:.12f} differ by more than {ACCURACY_MATCH}"
        )
    numpy_agreement = agreement_of(numpy_fn, baseline, test_images)
    torch_agreement = agreement_of(torch_fn, baseline, test_images)
    timed = np.ascontiguousarray(test_images[:batch_size])
    numpy_timing = _time_predict(numpy_fn, timed, batch_size, warmup, repeats, runtime="numpy")
    torch_timing = _time_predict(torch_fn, timed, batch_size, warmup, repeats, runtime="torch")
    shared = dict(
        parameters=count_parameters(config.params),
        stored_bytes=stored_bytes(config),
        flops=dominant_flops(config.params),
        activation_bytes=0,
        batch_size=batch_size,
        repeats=repeats,
    )
    numpy_row = Measurement(
        name=config.name,
        accuracy=numpy_accuracy,
        agreement=numpy_agreement,
        loss=numpy_loss,
        latency_p50_s=numpy_timing[0],
        latency_p95_s=numpy_timing[1],
        throughput_per_s=numpy_timing[2],
        blas_threads=numpy_timing[3],
        **shared,
    )
    torch_row = Measurement(
        name=config.name,
        accuracy=torch_accuracy,
        agreement=torch_agreement,
        loss=torch_loss,
        latency_p50_s=torch_timing[0],
        latency_p95_s=torch_timing[1],
        throughput_per_s=torch_timing[2],
        blas_threads=torch_timing[3],
        **shared,
    )
    return DualMeasurement(
        name=config.name,
        parameters=shared["parameters"],
        stored_bytes=shared["stored_bytes"],
        flops=shared["flops"],
        numpy=numpy_row,
        torch=torch_row,
    )


def _time_predict(predict_fn, timed, batch_size, warmup, repeats, runtime: str):
    with _runtime_threads(runtime):
        for _iteration in range(warmup):
            predict_fn(timed)
        times = []
        for _iteration in range(repeats):
            started = time.perf_counter()
            predict_fn(timed)
            times.append(time.perf_counter() - started)
        threads = _thread_description(runtime)
    median, tail, throughput = summarize_latencies(times, batch_size)
    return median, tail, throughput, threads


@contextmanager
def _runtime_threads(runtime: str):
    if runtime == "numpy":
        with one_blas_thread():
            yield
        return
    if runtime != "torch":
        raise ValueError(f"runtime must be numpy or torch, got {runtime}")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _thread_description(runtime: str) -> str:
    if runtime == "numpy":
        return blas_thread_description()
    return f"torch threads={torch.get_num_threads()}"


def write_csv(path: Path, rows: list[DualMeasurement]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "name",
        "accuracy_numpy",
        "accuracy_torch",
        "agreement_numpy",
        "agreement_torch",
        "flops",
        "stored_bytes",
        "numpy_p50_s",
        "numpy_throughput_per_s",
        "torch_p50_s",
        "torch_throughput_per_s",
        "numpy_threads",
        "torch_threads",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "name": row.name,
                    "accuracy_numpy": row.numpy.accuracy,
                    "accuracy_torch": row.torch.accuracy,
                    "agreement_numpy": row.numpy.agreement,
                    "agreement_torch": row.torch.agreement,
                    "flops": row.flops,
                    "stored_bytes": row.stored_bytes,
                    "numpy_p50_s": row.numpy.latency_p50_s,
                    "numpy_throughput_per_s": row.numpy.throughput_per_s,
                    "torch_p50_s": row.torch.latency_p50_s,
                    "torch_throughput_per_s": row.torch.throughput_per_s,
                    "numpy_threads": row.numpy.blas_threads,
                    "torch_threads": row.torch.blas_threads,
                }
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
        "# Transformer PyTorch runtime path",
        "",
        "The transformer grid was timed in NumPy. This note times the same networks again with a float64 PyTorch forward, on the same machine and in the same process as a NumPy re-timing.",
        "",
        "The specification is `docs/specs/transformer-pytorch-combined-grid.md`. The earlier dual-kernel protocol is `docs/specs/transformer-pytorch-runtime.md`. The converted weights still come from the NumPy checkpoint. The question is which transformer speed conclusions survive a second kernel.",
        "",
        "## Protocol",
        "",
        f"Hardware: {hardware if hardware.endswith('.') else hardware + '.'}",
        "",
        f"The checkpoint re-scored at test accuracy {baseline_accuracy:.4f}. The floor is {floor:.2f} of that re-score, {required:.4f}. NumPy and PyTorch must agree on accuracy within 1e-12 for every configuration. A larger gap fails the run.",
        "",
        f"Latency times one batch of {batch_size} test images. {warmup} warmup iterations are discarded and {repeats} iterations are kept. For each configuration NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.",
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
            "At least one runtime had no configuration above the floor. The floor was not lowered."
        )
    elif numpy_choice.chosen.name == torch_choice.chosen.name:
        lines.append(
            f"Both runtimes pick **{numpy_choice.chosen.name}**. "
            "The transformer speed winner is not a NumPy-only artifact on this machine."
        )
    else:
        lines.append(
            f"The choices differ. NumPy picks **{numpy_choice.chosen.name}** and "
            f"PyTorch picks **{torch_choice.chosen.name}**. "
            "That difference is a runtime result, not a change to the conversion grid."
        )
    lines.extend(["", "## Reading", ""])
    lines.extend(_observations(rows, numpy_choice, torch_choice, required))
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "This is float64 on CPU, one batch size, one thread per timed loop. "
            f"NumPy reported {rows[0].numpy.blas_threads}. PyTorch reported {rows[0].torch.blas_threads}. "
            "A CUDA build of PyTorch may be installed and still unused. "
            "Scaled INT8 accumulates in float64; it does not claim an integer GEMM. "
            "Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. "
            "The NumPy transformer report and the MLP PyTorch-runtime note are separate measurements. "
            "This dual-kernel table includes the head-prune plus FFN-prune combination rows.",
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


def _observations(rows, numpy_choice, torch_choice, required: float) -> list[str]:
    notes: list[str] = []
    by_name = {row.name: row for row in rows}
    baseline = by_name.get("baseline")
    scaled = by_name.get("int8 scaled")
    if baseline is not None and scaled is not None:
        if scaled.numpy.throughput_per_s < baseline.numpy.throughput_per_s:
            notes.append(
                "On NumPy, scaled INT8 stayed slower than the baseline: "
                f"{scaled.numpy.throughput_per_s:.1f} against {baseline.numpy.throughput_per_s:.1f}."
            )
        elif scaled.numpy.throughput_per_s > baseline.numpy.throughput_per_s:
            notes.append(
                "On NumPy, scaled INT8 was faster than the baseline: "
                f"{scaled.numpy.throughput_per_s:.1f} against {baseline.numpy.throughput_per_s:.1f}."
            )
        if scaled.torch.throughput_per_s < baseline.torch.throughput_per_s:
            notes.append(
                "On PyTorch, scaled INT8 stayed slower than the baseline: "
                f"{scaled.torch.throughput_per_s:.1f} against {baseline.torch.throughput_per_s:.1f}."
            )
        elif scaled.torch.throughput_per_s > baseline.torch.throughput_per_s:
            notes.append(
                "On PyTorch, scaled INT8 was faster than the baseline: "
                f"{scaled.torch.throughput_per_s:.1f} against {baseline.torch.throughput_per_s:.1f}."
            )
    half = by_name.get("ffn low-rank 0.5 + recover")
    if baseline is not None and half is not None:
        notes.append(
            "Explicit half-rank FFN factors cut FLOPs from "
            f"{baseline.flops} to {half.flops}. "
            f"NumPy throughput was {half.numpy.throughput_per_s:.1f} against baseline "
            f"{baseline.numpy.throughput_per_s:.1f}; PyTorch throughput was "
            f"{half.torch.throughput_per_s:.1f} against baseline {baseline.torch.throughput_per_s:.1f}."
        )
    head = by_name.get("head prune 1 + recover")
    if head is not None:
        notes.append(
            f"Head prune 1 + recover scored {head.numpy.accuracy:.4f}. "
            f"The floor is {required:.4f}."
        )
    fastest_torch = max(rows, key=lambda row: row.torch.throughput_per_s)
    notes.append(
        f"The fastest PyTorch row is {fastest_torch.name} at "
        f"{fastest_torch.torch.throughput_per_s:.1f} examples per second, "
        f"accuracy {fastest_torch.torch.accuracy:.4f}. "
        f"The floor is {required:.4f}."
    )
    combined = by_name.get("head prune 1 + ffn prune 30% + recover")
    if combined is not None:
        notes.append(
            "Head prune 1 + ffn prune 30% + recover scored "
            f"{combined.numpy.accuracy:.4f}. NumPy throughput was "
            f"{combined.numpy.throughput_per_s:.1f}; PyTorch throughput was "
            f"{combined.torch.throughput_per_s:.1f}."
        )
    combined_two = by_name.get("head prune 2 + ffn prune 30% + recover")
    if combined_two is not None:
        notes.append(
            "Head prune 2 + ffn prune 30% + recover scored "
            f"{combined_two.numpy.accuracy:.4f}. NumPy throughput was "
            f"{combined_two.numpy.throughput_per_s:.1f}; PyTorch throughput was "
            f"{combined_two.torch.throughput_per_s:.1f}."
        )
    if numpy_choice.chosen is not None and torch_choice.chosen is not None:
        left = by_name[numpy_choice.chosen.name]
        right = by_name[torch_choice.chosen.name]
        notes.append(
            f"NumPy throughput for its choice was {left.numpy.throughput_per_s:.1f}; "
            f"PyTorch throughput for its choice was {right.torch.throughput_per_s:.1f}."
        )
    return notes


def _write_partial(output: Path, finished: list[DualMeasurement]) -> None:
    if not finished:
        return
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "results.csv", finished)
    (output / "failed.txt").write_text(f"wrote {len(finished)} finished rows\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Time the transformer conversions under NumPy and under PyTorch."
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
    parser.add_argument("--recovery-steps", type=int, default=400)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/runs/transformer-runtime"),
    )
    parser.add_argument(
        "--publish",
        type=Path,
        default=None,
        help="Also write transformer-pytorch-runtime.md into this directory.",
    )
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
    except BaselineMismatch as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from error

    train_x, train_y, _val_x, _val_y = split_train_validation(
        dataset.train_images, dataset.train_labels, validation_size=5_000
    )
    configs = build_configurations(
        trained.params, train_x, train_y, recovery_steps=args.recovery_steps
    )
    require_combination_grid(trained.params, configs)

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
                f"{row.name:<40} acc {row.numpy.accuracy:.4f}  "
                f"numpy {row.numpy.throughput_per_s:.1f}/s  "
                f"torch {row.torch.throughput_per_s:.1f}/s",
                flush=True,
            )
    except AccuracyMismatch as error:
        _write_partial(args.output_dir, finished)
        print(error, file=sys.stderr)
        raise SystemExit(1) from error
    except Exception as error:
        _write_partial(args.output_dir, finished)
        failed = configs[len(finished)].name if len(finished) < len(configs) else "unknown"
        print(f"failed on {failed}: {error}", file=sys.stderr)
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
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "results.csv", finished)
    (output / "report.md").write_text(report)
    if args.publish is not None:
        args.publish.mkdir(parents=True, exist_ok=True)
        (args.publish / "transformer-pytorch-runtime.md").write_text(report)
    print(f"wrote {output}", flush=True)


if __name__ == "__main__":
    main()
