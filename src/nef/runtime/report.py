"""CSV and the PyTorch-runtime note."""

from __future__ import annotations

import csv
from pathlib import Path

from nef.frontier.select import select_under_floor
from nef.runtime.compare import DualMeasurement


def write_csv(path: Path, rows: list[DualMeasurement]) -> None:
    """Write one row per configuration with both runtimes."""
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
    """Return the note that compares the two runtimes under the same floor."""
    required = floor * baseline_accuracy
    numpy_choice = select_under_floor(
        [row.numpy for row in rows], baseline_accuracy, floor
    )
    torch_choice = select_under_floor(
        [row.torch for row in rows], baseline_accuracy, floor
    )
    lines = [
        "# PyTorch runtime path",
        "",
        "Version 1 timed every conversion in NumPy. This note times the same networks again with a dense PyTorch matmul, on the same machine and in the same process as a NumPy re-timing.",
        "",
        "The specification is `docs/specs/pytorch-runtime.md`. The converted weights still come from the NumPy checkpoint. The question is which version-1 speed conclusions survive a second kernel.",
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
        lines.append("At least one runtime had no configuration above the floor. The floor was not lowered.")
    elif numpy_choice.chosen.name == torch_choice.chosen.name:
        lines.append(
            f"Both runtimes pick **{numpy_choice.chosen.name}**. "
            "The version-1 speed winner is not a NumPy-only artifact on this machine."
        )
    else:
        lines.append(
            f"The choices differ. NumPy picks **{numpy_choice.chosen.name}** and "
            f"PyTorch picks **{torch_choice.chosen.name}**. "
            "That difference is a runtime result, not a change to the conversion grid."
        )
    lines.extend(["", "## Reading", ""])
    lines.extend(_observations(rows, numpy_choice, torch_choice))
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "This is float64 on CPU, one batch size, one thread per timed loop. "
            f"NumPy reported {rows[0].numpy.blas_threads}. PyTorch reported {rows[0].torch.blas_threads}. "
            "A CUDA build of PyTorch may be installed and still unused. "
            "Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. "
            "The version-1 report and the layer-sensitivity note are separate measurements.",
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


def _observations(rows, numpy_choice, torch_choice) -> list[str]:
    notes: list[str] = []
    by_name = {row.name: row for row in rows}
    baseline = by_name.get("baseline")
    scaled = by_name.get("int8 scaled")
    if baseline is not None and scaled is not None:
        if scaled.numpy.throughput_per_s < baseline.numpy.throughput_per_s:
            notes.append(
                f"On NumPy, scaled INT8 stayed slower than the baseline: "
                f"{scaled.numpy.throughput_per_s:.0f} against {baseline.numpy.throughput_per_s:.0f}."
            )
        if scaled.torch.throughput_per_s < baseline.torch.throughput_per_s:
            notes.append(
                f"On PyTorch, scaled INT8 stayed slower than the baseline: "
                f"{scaled.torch.throughput_per_s:.0f} against {baseline.torch.throughput_per_s:.0f}."
            )
        elif scaled.torch.throughput_per_s > baseline.torch.throughput_per_s:
            notes.append(
                f"On PyTorch, scaled INT8 was faster than the baseline: "
                f"{scaled.torch.throughput_per_s:.0f} against {baseline.torch.throughput_per_s:.0f}. "
                "That reverses the NumPy storage-versus-speed reading for this path."
            )
    if numpy_choice.chosen is not None and torch_choice.chosen is not None:
        left = by_name[numpy_choice.chosen.name]
        right = by_name[torch_choice.chosen.name]
        notes.append(
            f"NumPy throughput for its choice was {left.numpy.throughput_per_s:.1f}; "
            f"PyTorch throughput for its choice was {right.torch.throughput_per_s:.1f}."
        )
    return notes
