"""CSV, the frontier figure, and the version-1 report text."""

from __future__ import annotations

import csv
from pathlib import Path

from nef.bench.protocol import Measurement
from nef.frontier.select import Selection, pareto_frontier


def _labels_to_draw(
    measurements: list[Measurement],
    selection: Selection,
) -> list[tuple[Measurement, tuple[int, int], str]]:
    """Name the choice and the fastest frontier point.

    The other frontier names sit in one cluster beside the floor. The table
    lists them. Two labels are enough to read the figure.
    """
    frontier = pareto_frontier(measurements)
    picked: list[Measurement] = []
    seen: set[str] = set()

    def add(row: Measurement | None) -> None:
        if row is None or row.name in seen:
            return
        seen.add(row.name)
        picked.append(row)

    add(selection.chosen)
    fastest = None
    if frontier:
        fastest = max(frontier, key=lambda row: (row.throughput_per_s, row.accuracy))
        add(fastest)
    labeled = []
    for row in picked:
        if fastest is not None and row.name == fastest.name:
            labeled.append((row, (-6, 8), "right"))
        else:
            labeled.append((row, (12, 8), "left"))
    return labeled


def _observations(measurements: list[Measurement]) -> list[str]:
    """Sentences that follow from this run's rows, when those rows exist."""
    by_name = {row.name: row for row in measurements}
    notes: list[str] = []
    baseline = by_name.get("baseline")
    scaled = by_name.get("int8 scaled")
    dequant = by_name.get("int8 dequant")
    if baseline is not None and scaled is not None and scaled.flops == baseline.flops:
        if scaled.throughput_per_s < baseline.throughput_per_s:
            notes.append(
                f"The scaled INT8 path stores {scaled.stored_bytes} bytes against the baseline's "
                f"{baseline.stored_bytes} and keeps the same {scaled.flops} FLOPs. "
                f"Its throughput was {scaled.throughput_per_s:.0f} examples per second against "
                f"the baseline's {baseline.throughput_per_s:.0f}. On this runtime the smaller stored form was slower."
            )
    if baseline is not None and dequant is not None and dequant.flops == baseline.flops:
        ratio = dequant.throughput_per_s / baseline.throughput_per_s
        if 0.95 <= ratio <= 1.05:
            notes.append(
                f"The dequant path multiplies the same shapes as the baseline. "
                f"Its throughput was {dequant.throughput_per_s:.0f} examples per second against "
                f"{baseline.throughput_per_s:.0f}, within 5% on this run."
            )
    return notes


def write_csv(path: Path, measurements: list[Measurement]) -> None:
    """Write one row per configuration."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "name",
        "accuracy",
        "agreement",
        "loss",
        "parameters",
        "stored_bytes",
        "flops",
        "activation_bytes",
        "latency_p50_s",
        "latency_p95_s",
        "throughput_per_s",
        "batch_size",
        "repeats",
        "blas_threads",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in measurements:
            writer.writerow({field: getattr(row, field) for field in fields})


def write_frontier_plot(
    path: Path,
    measurements: list[Measurement],
    selection: Selection,
) -> None:
    """Scatter accuracy against throughput and mark the floor and the choice."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    frontier = {row.name for row in pareto_frontier(measurements)}
    figure, axis = plt.subplots(figsize=(8.2, 5.2))
    other_x, other_y = [], []
    front_x, front_y = [], []
    for row in measurements:
        if row.name in frontier:
            front_x.append(row.throughput_per_s)
            front_y.append(row.accuracy)
        else:
            other_x.append(row.throughput_per_s)
            other_y.append(row.accuracy)
    axis.scatter(other_x, other_y, label="other configurations")
    axis.scatter(front_x, front_y, label="Pareto frontier")
    if selection.chosen is not None:
        axis.scatter(
            [selection.chosen.throughput_per_s],
            [selection.chosen.accuracy],
            s=90,
            zorder=3,
            label="chosen",
        )
    axis.axhline(selection.required_accuracy, linestyle="--", label="quality floor")
    for row, offset, alignment in _labels_to_draw(measurements, selection):
        axis.annotate(
            row.name,
            (row.throughput_per_s, row.accuracy),
            textcoords="offset points",
            xytext=offset,
            ha=alignment,
            fontsize=8,
        )
    axis.set_xlabel("Throughput (examples / second)")
    axis.set_ylabel("Test accuracy")
    axis.set_title("Neural efficiency frontier, Fashion-MNIST MLP")
    axis.legend(loc="best", fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def render_report(
    measurements: list[Measurement],
    selection: Selection,
    hardware: str,
    batch_size: int,
    warmup: int,
    repeats: int,
) -> str:
    """Return the version-1 methods-and-results note for this run."""
    frontier = pareto_frontier(measurements)
    lines = [
        "# Neural efficiency frontier, version 1",
        "",
        "How far can the computation of one trained Fashion-MNIST network change before its useful behavior drops, and which of those changes is faster once it is timed?",
        "",
        "The network is a multilayer perceptron, 784 → 128 → 64 → 10, trained from scratch in NumPy. The baseline is the seed-0 checkpoint. Conversions are INT8 weights, structured pruning, and low-rank factorization, plus a 400-step Adam recovery on the training set for the rows that say so. Derivations live in `docs/learning/`. This note is the measurement.",
        "",
        "## Protocol",
        "",
        "Hardware: " + (hardware if hardware.endswith(".") else hardware + "."),
        "",
        "Accuracy is the fraction of the 10,000 test images whose largest probability matches the label. Agreement is the fraction whose predicted class matches the baseline. Both use the full test set, once, after the configuration is frozen. The test set did not choose the pruning fractions, the ranks, or the recovery cap.",
        "",
        f"Latency times one fixed batch of {batch_size} test images. {warmup} warmup iterations are discarded. The next {repeats} iterations are kept. The table reports the median and the 95th percentile of those iterations. Throughput is the timed examples divided by the sum of the timed iterations, so warmup is not in the rate. BLAS is limited to one thread for the timed loop when the runtime allows it. The hardware line is the thread count that limit reported.",
        "",
        "FLOPs count multiply-adds from the matrix shapes that actually run, two per product entry. Stored bytes are the parameters as kept: int8 codes plus float scales and biases for an INT8 row, float64 weights and biases otherwise. Activation bytes are an accounting estimate of the input, pre-activations, and hidden outputs retained for the timed batch. They are not a resident-set measurement. No power or energy is claimed.",
        "",
        f"The quality floor is {selection.floor:.2f} of the baseline accuracy, which means test accuracy at least {selection.required_accuracy:.4f}. The choice is the highest throughput among rows that clear it. The floor is not lowered when none do.",
        "",
        "## Results",
        "",
        "| Config | Accuracy | Agreement | FLOPs | Bytes | p50 ms | p95 ms | Throughput /s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in measurements:
        lines.append(
            f"| {row.name} | {row.accuracy:.4f} | {row.agreement:.4f} | {row.flops} | "
            f"{row.stored_bytes} | {row.latency_p50_s * 1000:.3f} | "
            f"{row.latency_p95_s * 1000:.3f} | {row.throughput_per_s:.1f} |"
        )
    lines.extend(
        [
            "",
            "Pareto frontier, accuracy against throughput: " + ", ".join(row.name for row in frontier) + ".",
            "",
        ]
    )
    for note in _observations(measurements):
        lines.append(note)
        lines.append("")
    if selection.chosen is None:
        closest = selection.closest
        assert closest is not None
        lines.append(
            f"No configuration reached {selection.required_accuracy:.4f}. "
            f"The closest is {closest.name} at accuracy {closest.accuracy:.4f} "
            f"and throughput {closest.throughput_per_s:.1f} examples per second. "
            "The floor was not changed."
        )
    else:
        chosen = selection.chosen
        lines.append(
            f"Chosen configuration: **{chosen.name}**. "
            f"Test accuracy {chosen.accuracy:.4f}, agreement {chosen.agreement:.4f}, "
            f"median latency {chosen.latency_p50_s * 1000:.3f} ms, "
            f"throughput {chosen.throughput_per_s:.1f} examples per second."
        )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "This is a small MLP timed in NumPy on one CPU, at one batch size. "
            f"The timed loop reported {measurements[0].blas_threads}. "
            "A smaller FLOP count is a property of the shapes. The throughput column is one run of the timed loop, so configurations a few percent apart can swap order on a repeat. Weight-only INT8 does not quantize activations. Recovery is 400 Adam steps, not a search over training budgets. Low-rank factors are an SVD truncation of the trained weights. Nothing here is a new architecture, an energy measurement, or a comparison with an unpublished converter.",
            "",
        ]
    )
    return "\n".join(lines)
