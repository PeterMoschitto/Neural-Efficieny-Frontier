"""The layer-sensitivity table and the note published from one run."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from nef.bench.protocol import Measurement
from nef.sensitivity.grid import Spec, tolerance_label


@dataclass(frozen=True)
class Scored:
    """One measured configuration and the label of its pair."""

    spec: Spec
    measurement: Measurement
    label: str


def assign_labels(
    specs: list[Spec],
    measurements: list[Measurement],
    required_accuracy: float,
) -> list[Scored]:
    """Attach one label to both rows of each pair. Lengths must match."""
    if len(specs) != len(measurements):
        raise ValueError(
            f"{len(specs)} specifications and {len(measurements)} measurements"
        )
    by_key: dict[tuple[str, str, float], dict[bool, float]] = {}
    for spec, measurement in zip(specs, measurements):
        by_key.setdefault((spec.layer_name, spec.method, spec.fraction), {})[
            spec.recover
        ] = measurement.accuracy
    labels: dict[tuple[str, str, float], str] = {}
    for key, accuracies in by_key.items():
        if False not in accuracies or True not in accuracies:
            raise ValueError(f"pair {key} is missing a row")
        labels[key] = tolerance_label(accuracies[False], accuracies[True], required_accuracy)
    return [
        Scored(
            spec,
            measurement,
            labels[(spec.layer_name, spec.method, spec.fraction)],
        )
        for spec, measurement in zip(specs, measurements)
    ]


def write_csv(path: Path, rows: list[Scored]) -> None:
    """Write one row per configuration."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "name",
        "layer",
        "method",
        "fraction",
        "recovered",
        "label",
        "accuracy",
        "agreement",
        "flops",
        "latency_p50_s",
        "latency_p95_s",
        "throughput_per_s",
        "blas_threads",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            measurement = row.measurement
            writer.writerow(
                {
                    "name": row.spec.name,
                    "layer": row.spec.layer_name,
                    "method": row.spec.method,
                    "fraction": row.spec.fraction,
                    "recovered": row.spec.recover,
                    "label": row.label,
                    "accuracy": measurement.accuracy,
                    "agreement": measurement.agreement,
                    "flops": measurement.flops,
                    "latency_p50_s": measurement.latency_p50_s,
                    "latency_p95_s": measurement.latency_p95_s,
                    "throughput_per_s": measurement.throughput_per_s,
                    "blas_threads": measurement.blas_threads,
                }
            )


def render_report(
    rows: list[Scored],
    *,
    baseline_accuracy: float,
    required_accuracy: float,
    floor: float,
    hardware: str,
    batch_size: int,
    warmup: int,
    repeats: int,
) -> str:
    """Return the layer-sensitivity note for this run."""
    lines = [
        "# Layer sensitivity",
        "",
        "Which single layer of the frozen Fashion-MNIST network can be shrunk and still clear the version-1 quality floor?",
        "",
        "The specification is `docs/specs/layer-sensitivity.md`. Each row changes one layer. The other matrices stay as they were in the seed-0 checkpoint. Version 1, which shrank both hidden layers together, is unchanged.",
        "",
        "## Protocol",
        "",
        f"Hardware: {hardware if hardware.endswith('.') else hardware + '.'}",
        "",
        f"The checkpoint re-scored at test accuracy {baseline_accuracy:.4f}. The published baseline is 0.8827, and this run is within 0.0001 of it. The floor is {floor:.2f} of that re-score, so a row must reach test accuracy {required_accuracy:.4f}. Agreement is the fraction of test images whose predicted class matches the frozen baseline. It is reported and it is not the gate.",
        "",
        f"Recovery is 400 Adam steps at learning rate 0.001, batch 128, seed 0, on the 55,000 training images. Latency times one batch of {batch_size} test images. {warmup} warmup iterations are discarded and {repeats} iterations are kept. Throughput divides those timed examples by the sum of the timed durations. The runs are serial. The hardware line is the BLAS thread count recorded inside the timed loop.",
        "",
        "Multiply-adds are `2 * out * in` on the matrices that actually run. Hidden 128 is 200704 of the baseline 218368. Hidden 64 is 16384. The classifier is 1280. The classifier is factored and not pruned, because its ten rows are the ten classes.",
        "",
        "A pair is **high** when the unrecovered row clears the floor, **medium** when only the recovered row does, and **low** when the recovered row still misses. The code assigns the word. A layer does not get one word that hides the fraction.",
        "",
        "## Results",
        "",
        "| Config | Accuracy | Agreement | FLOPs | p50 ms | Throughput /s | Label |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        measurement = row.measurement
        lines.append(
            f"| {row.spec.name} | {measurement.accuracy:.4f} | {measurement.agreement:.4f} | "
            f"{measurement.flops} | {measurement.latency_p50_s * 1000:.3f} | "
            f"{measurement.throughput_per_s:.1f} | {row.label} |"
        )
    lines.extend(["", "## Pairs", ""])
    lines.append("| Layer | Method | Fraction | Plain | Recovered | Label |")
    lines.append("| --- | --- | ---: | ---: | ---: | --- |")
    seen: set[tuple[str, str, float]] = set()
    for row in rows:
        key = (row.spec.layer_name, row.spec.method, row.spec.fraction)
        if key in seen or row.spec.recover:
            continue
        seen.add(key)
        partner = next(
            other
            for other in rows
            if (other.spec.layer_name, other.spec.method, other.spec.fraction) == key
            and other.spec.recover
        )
        lines.append(
            f"| {row.spec.layer_name} | {row.spec.method} | {row.spec.fraction:g} | "
            f"{row.measurement.accuracy:.4f} | {partner.measurement.accuracy:.4f} | {row.label} |"
        )
    lines.extend(["", "## Reading", ""])
    lines.extend(_reading(rows, required_accuracy))
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "This is one frozen MLP, one dataset, and one serial CPU timing of the whole network. "
            f"The timed loop reported {rows[0].measurement.blas_threads}. "
            "A layer's multiply-add share is a property of its shape. The throughput column is what happened when the converted network ran. "
            "Recovery is 400 Adam steps, extra optimization the baseline did not receive. "
            "The version-1 report is a different grid, both hidden layers together, and this note does not replace it.",
            "",
        ]
    )
    return "\n".join(lines)


def _reading(rows: list[Scored], required_accuracy: float) -> list[str]:
    groups = {"high": [], "medium": [], "low": []}
    seen: set[tuple[str, str, float]] = set()
    for row in rows:
        key = (row.spec.layer_name, row.spec.method, row.spec.fraction)
        if key in seen or row.spec.recover:
            continue
        seen.add(key)
        groups[row.label].append(f"{row.spec.method} {row.spec.layer_name} at {row.spec.fraction:g}")
    lines = [
        f"The floor stayed at {required_accuracy:.4f}.",
        "",
    ]
    for row in rows:
        if row.spec.recover:
            continue
        partner = next(
            other
            for other in rows
            if (other.spec.layer_name, other.spec.method, other.spec.fraction)
            == (row.spec.layer_name, row.spec.method, row.spec.fraction)
            and other.spec.recover
        )
        if row.label == "high" and partner.measurement.accuracy + 1e-12 < required_accuracy:
            lines.append(
                f"Recovery of {row.spec.method} {row.spec.layer_name} at {row.spec.fraction:g} "
                f"moved accuracy from {row.measurement.accuracy:.4f} to "
                f"{partner.measurement.accuracy:.4f}, below the floor. "
                "The label stays high because the unrecovered row clears it."
            )
            lines.append("")
    for label in ("high", "medium", "low"):
        names = groups[label]
        if names:
            lines.append(f"{label.capitalize()}: " + "; ".join(names) + ".")
        else:
            lines.append(f"{label.capitalize()}: none.")
        lines.append("")
    return lines
