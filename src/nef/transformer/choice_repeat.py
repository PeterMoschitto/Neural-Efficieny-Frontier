"""Repeat the timing of the transformer synthesis rows in a balanced order."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nef.bench.protocol import loss_and_accuracy_of, machine_description
from nef.data.fashion_mnist import load_fashion_mnist
from nef.train import split_train_validation
from nef.transformer.choice_synthesis import (
    ACCURACY_TOLERANCE,
    CHOICE_NAME,
    COMBINED_NAME,
    FACTORED_NAME,
    PUBLISHED_ACCURACY,
    ROW_NAMES,
    build_choice_synthesis_configurations,
)
from nef.transformer.model import loss_and_accuracy
from nef.transformer.runtime import (
    ACCURACY_MATCH,
    AccuracyMismatch,
    _time_predict,
    numpy_predict,
    require_published_baseline,
)
from nef.transformer.torch_forward import predict_configuration_torch
from nef.transformer.train import load_checkpoint

ROUNDS = 14
SEED = 0
BOOTSTRAP_RESAMPLES = 10_000
BATCH_SIZE = 64
WARMUP = 20
ITERATIONS = 100
FLOOR = 0.99
RUNTIMES = ("numpy", "torch")
RUNTIME_LABELS = {"numpy": "NumPy", "torch": "PyTorch"}
SYNTHESIS_CHOICE = f"int8 of {COMBINED_NAME}"
PAIRS = tuple((f"int8 of {name}", name) for name in (CHOICE_NAME, COMBINED_NAME, FACTORED_NAME))


@dataclass(frozen=True)
class RoundTiming:
    round_index: int
    position: int
    name: str
    runtime: str
    latency_p50_s: float
    throughput_per_s: float
    threads: str


@dataclass(frozen=True)
class RowSummary:
    name: str
    accuracy: float
    median: float
    q25: float
    q75: float
    low: float
    high: float
    wins: int


@dataclass(frozen=True)
class Comparison:
    left: str
    right: str
    ratio: float
    low: float
    high: float
    left_wins: int
    rounds: int

    @property
    def verdict(self) -> str:
        if self.low > 1.0:
            return "faster"
        if self.high < 1.0:
            return "slower"
        return "not distinguished"


@dataclass(frozen=True)
class RuntimeResult:
    runtime: str
    rows: tuple[RowSummary, ...]
    leader: RowSummary | None
    comparisons: tuple[Comparison, ...]
    pairs: tuple[Comparison, ...]

    @property
    def top_group(self) -> tuple[str, ...]:
        if self.leader is None:
            return ()
        tied = tuple(c.right for c in self.comparisons if c.verdict != "faster")
        return (self.leader.name, *tied)


def williams_schedule(names: tuple[str, ...] = ROW_NAMES, seed: int = SEED) -> list[tuple[str, ...]]:
    """Return a Williams design that balances position and adjacency."""
    count = len(names)
    if count < 2:
        raise ValueError("a schedule needs at least two rows")
    base = [0]
    low, high = 1, count - 1
    while len(base) < count:
        base.append(low)
        low += 1
        if len(base) < count:
            base.append(high)
            high -= 1
    sequences = [[(label + shift) % count for label in base] for shift in range(count)]
    if count % 2 == 1:
        sequences += [sequence[::-1] for sequence in sequences]
    generator = np.random.default_rng(seed)
    labels = [names[index] for index in generator.permutation(count)]
    order = generator.permutation(len(sequences))
    schedule = [tuple(labels[label] for label in sequences[index]) for index in order]
    require_balanced_schedule(schedule, names)
    return schedule


def require_balanced_schedule(schedule: list[tuple[str, ...]], names: tuple[str, ...]) -> None:
    count = len(names)
    rounds = len(schedule)
    if rounds == 0 or rounds % count != 0:
        raise SystemExit(f"{rounds} rounds cannot balance {count} rows")
    per_slot = rounds // count
    positions: Counter = Counter()
    adjacency: Counter = Counter()
    for sequence in schedule:
        if sorted(sequence) != sorted(names):
            raise SystemExit("every round must time each row once")
        positions.update((name, position) for position, name in enumerate(sequence))
        adjacency.update(zip(sequence, sequence[1:]))
    if len(positions) != count * count or set(positions.values()) != {per_slot}:
        raise SystemExit("schedule does not balance positions")
    if len(adjacency) != count * (count - 1) or set(adjacency.values()) != {per_slot}:
        raise SystemExit("schedule does not balance adjacency")


def runtime_order(round_index: int) -> tuple[str, str]:
    return RUNTIMES if round_index % 2 == 0 else RUNTIMES[::-1]


def compare(left: str, right: str, left_values, right_values) -> Comparison:
    ratios = np.asarray(left_values, dtype=np.float64) / np.asarray(right_values, dtype=np.float64)
    generator = np.random.default_rng(SEED)
    draws = generator.integers(0, ratios.size, size=(BOOTSTRAP_RESAMPLES, ratios.size))
    medians = np.median(ratios[draws], axis=1)
    low, high = np.percentile(medians, [2.5, 97.5])
    return Comparison(
        left=left,
        right=right,
        ratio=float(np.median(ratios)),
        low=float(low),
        high=float(high),
        left_wins=int(np.sum(ratios > 1.0)),
        rounds=int(ratios.size),
    )


def summarize_runtime(
    runtime: str,
    throughputs: dict[str, list[float]],
    accuracies: dict[str, float],
    required: float,
) -> RuntimeResult:
    names = list(throughputs)
    arrays = {name: np.asarray(throughputs[name], dtype=np.float64) for name in names}
    lengths = {values.size for values in arrays.values()}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError("every row needs the same positive number of rounds")
    for name, values in arrays.items():
        if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
            raise ValueError(f"{name} has a throughput that is not finite and positive")
    eligible = [name for name in names if accuracies[name] + 1e-12 >= required]
    wins: Counter = Counter()
    if eligible:
        stacked = np.stack([arrays[name] for name in eligible])
        wins.update(eligible[index] for index in np.argmax(stacked, axis=0))
    rows = []
    for name in names:
        values = arrays[name]
        q25, median, q75 = np.percentile(values, [25, 50, 75])
        rows.append(
            RowSummary(
                name=name,
                accuracy=accuracies[name],
                median=float(median),
                q25=float(q25),
                q75=float(q75),
                low=float(values.min()),
                high=float(values.max()),
                wins=wins[name],
            )
        )
    candidates = [row for row in rows if row.name in eligible]
    leader = max(candidates, key=lambda row: (row.median, row.accuracy)) if candidates else None
    comparisons: tuple[Comparison, ...] = ()
    if leader is not None:
        others = sorted(
            (row for row in candidates if row.name != leader.name),
            key=lambda row: -row.median,
        )
        comparisons = tuple(
            compare(leader.name, row.name, arrays[leader.name], arrays[row.name])
            for row in others
        )
    pairs = tuple(
        compare(int8, source, arrays[int8], arrays[source])
        for int8, source in PAIRS
        if int8 in arrays and source in arrays
    )
    return RuntimeResult(runtime, tuple(rows), leader, comparisons, pairs)


def conclusion(results: list[RuntimeResult]) -> str:
    if any(result.leader is None for result in results):
        return "No row cleared the floor. The floor was not lowered."
    leaders = {result.leader.name for result in results}
    if len(leaders) == 1 and all(len(result.top_group) == 1 for result in results):
        leader = results[0].leader.name
        return (
            f"Both runtimes confirm **{leader}**. It has the highest median throughput "
            "and is distinguishably faster than every other qualifying row on each runtime."
        )
    parts = []
    for result in results:
        group = "; ".join(f"`{name}`" for name in result.top_group)
        parts.append(f"{RUNTIME_LABELS[result.runtime]} top group: {group}.")
    shared = [
        name
        for name in results[0].top_group
        if all(name in result.top_group for result in results[1:])
    ]
    if shared:
        listed = "; ".join(f"`{name}`" for name in shared)
        parts.append(f"Rows in both top groups: {listed}.")
    else:
        parts.append("No row is in both top groups.")
    parts.append("This note does not confirm a single transformer choice.")
    return " ".join(parts)


def _percent(ratio: float) -> str:
    return f"{(ratio - 1.0) * 100:+.2f}%"


def _interval(comparison: Comparison) -> str:
    return f"{_percent(comparison.low)} to {_percent(comparison.high)}"


def render_report(
    results: list[RuntimeResult],
    *,
    baseline_accuracy: float,
    floor: float,
    hardware: str,
    rounds: int,
    batch_size: int,
    warmup: int,
    iterations: int,
) -> str:
    required = floor * baseline_accuracy
    lines = [
        "# Transformer choice repeat timing",
        "",
        f"The synthesis note timed seven rows once each in a fixed order and chose `{SYNTHESIS_CHOICE}`. This note times the same rows over repeated rounds in a balanced order.",
        "",
        "The specification is `docs/specs/transformer-choice-repeat.md`. The synthesis note and the earlier notes are unchanged.",
        "",
        "## Protocol",
        "",
        f"Hardware: {hardware if hardware.endswith('.') else hardware + '.'}",
        "",
        f"The checkpoint re-scored at test accuracy {baseline_accuracy:.4f}. The floor is {floor:.2f} of that re-score, {required:.4f}. Each row was rebuilt once and scored once. NumPy and PyTorch agreed on accuracy within 1e-12.",
        "",
        f"{rounds} rounds follow a Williams balanced order, so each row takes each position equally often and each ordered pair of rows is adjacent equally often. The runtime timed first alternates between rounds. Each timing uses one batch of {batch_size} test images, {warmup} discarded warmups, and {iterations} kept iterations. CUDA is not used.",
        "",
        f"Differences are paired within a round. The interval is a 95% percentile bootstrap of the median paired ratio, from {BOOTSTRAP_RESAMPLES:,} resamples. A row is distinguishably faster when the whole interval is above zero.",
        "",
        "## Conclusion",
        "",
        conclusion(results),
    ]
    for result in results:
        label = RUNTIME_LABELS[result.runtime]
        lines.extend(
            [
                "",
                f"## {label}",
                "",
                "| Config | Acc | Median /s | Middle half /s | Range /s | Rounds fastest |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in result.rows:
            lines.append(
                f"| {row.name} | {row.accuracy:.4f} | {row.median:.1f} | "
                f"{row.q25:.1f} to {row.q75:.1f} | {row.low:.1f} to {row.high:.1f} | "
                f"{row.wins} of {rounds} |"
            )
        if result.leader is not None:
            lines.extend(
                [
                    "",
                    f"Leader by median: **{result.leader.name}**.",
                    "",
                    "| Leader against | Median difference | 95% interval | Rounds leader faster | Verdict |",
                    "| --- | ---: | ---: | ---: | --- |",
                ]
            )
            for comparison in result.comparisons:
                verdict = (
                    "leader faster" if comparison.verdict == "faster" else "not distinguished"
                )
                lines.append(
                    f"| {comparison.right} | {_percent(comparison.ratio)} | {_interval(comparison)} | "
                    f"{comparison.left_wins} of {comparison.rounds} | {verdict} |"
                )
        lines.extend(
            [
                "",
                "| INT8 row against its float row | Median difference | 95% interval | Rounds INT8 faster | Verdict |",
                "| --- | ---: | ---: | ---: | --- |",
            ]
        )
        verdicts = {
            "faster": "INT8 faster",
            "slower": "float faster",
            "not distinguished": "not distinguished",
        }
        for pair in result.pairs:
            lines.append(
                f"| {pair.right} | {_percent(pair.ratio)} | {_interval(pair)} | "
                f"{pair.left_wins} of {pair.rounds} | {verdicts[pair.verdict]} |"
            )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "This is float64 on one CPU, one batch size, one thread per timed loop, and one process. "
            "The rounds measure timing noise on this machine. They do not cover other hardware or other training seeds. "
            "The leader is picked from the same rounds that are used to compare it, and the intervals are not adjusted for the number of comparisons. "
            "A row that is not distinguished from the leader may still differ by less than this run can resolve. "
            "This table covers the seven synthesis rows only.",
            "",
        ]
    )
    return "\n".join(lines)


def write_rounds_csv(path: Path, timings: list[RoundTiming]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["round", "position", "name", "runtime", "latency_p50_s", "throughput_per_s", "threads"]
        )
        for timing in timings:
            writer.writerow(
                [
                    timing.round_index,
                    timing.position,
                    timing.name,
                    timing.runtime,
                    f"{timing.latency_p50_s:.9f}",
                    f"{timing.throughput_per_s:.4f}",
                    timing.threads,
                ]
            )


def require_pinned_protocol(args: argparse.Namespace) -> None:
    pinned = {
        "quality_floor": FLOOR,
        "batch_size": BATCH_SIZE,
        "warmup": WARMUP,
        "repeats": ITERATIONS,
        "rounds": ROUNDS,
    }
    for key, value in pinned.items():
        if getattr(args, key) != value:
            raise SystemExit(f"--publish needs {key}={value}, got {getattr(args, key)}")


def score_row(name: str, numpy_fn, torch_fn, images, labels) -> float:
    _loss, numpy_accuracy = loss_and_accuracy_of(numpy_fn, images, labels)
    _loss, torch_accuracy = loss_and_accuracy_of(torch_fn, images, labels)
    if abs(numpy_accuracy - torch_accuracy) > ACCURACY_MATCH:
        raise AccuracyMismatch(
            f"{name}: NumPy accuracy {numpy_accuracy:.12f} and "
            f"PyTorch accuracy {torch_accuracy:.12f} differ by more than {ACCURACY_MATCH}"
        )
    published = PUBLISHED_ACCURACY[name]
    if abs(numpy_accuracy - published) > ACCURACY_TOLERANCE:
        raise SystemExit(
            f"{name} NumPy accuracy {numpy_accuracy:.6f} is outside "
            f"{published:.4f} ± {ACCURACY_TOLERANCE}"
        )
    return numpy_accuracy


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Repeat the timing of the transformer synthesis rows in a balanced order."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("experiments/runs/fashion-mnist-transformer.npz"),
    )
    parser.add_argument("--quality-floor", type=float, default=FLOOR)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--repeats", type=int, default=ITERATIONS)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/runs/transformer-choice-repeat"),
    )
    parser.add_argument("--publish", type=Path, default=None)
    args = parser.parse_args(argv)
    if not 0.0 < args.quality_floor <= 1.0:
        raise SystemExit(f"quality floor must lie in (0, 1], got {args.quality_floor}")
    if args.rounds <= 0 or args.rounds % ROUNDS != 0:
        raise SystemExit(f"rounds must be a positive multiple of {ROUNDS}, got {args.rounds}")
    if args.publish is not None:
        require_pinned_protocol(args)

    schedule = williams_schedule() * (args.rounds // ROUNDS)
    require_balanced_schedule(schedule, ROW_NAMES)

    dataset = load_fashion_mnist(args.data_dir)
    trained = load_checkpoint(args.checkpoint)
    _loss, baseline_accuracy = loss_and_accuracy(
        dataset.test_images, dataset.test_labels, trained.params
    )
    try:
        require_published_baseline(baseline_accuracy)
    except Exception as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from error

    train_x, train_y, _val_x, _val_y = split_train_validation(
        dataset.train_images, dataset.train_labels, validation_size=5_000
    )
    print("building choice synthesis rows", flush=True)
    configs = build_choice_synthesis_configurations(trained.params, train_x, train_y)

    predictors = {}
    accuracies = {}
    try:
        for config in configs:
            functions = {"numpy": numpy_predict(config), "torch": predict_configuration_torch(config)}
            accuracies[config.name] = score_row(
                config.name,
                functions["numpy"],
                functions["torch"],
                dataset.test_images,
                dataset.test_labels,
            )
            predictors[config.name] = functions
            print(f"{config.name:<72} acc {accuracies[config.name]:.4f}", flush=True)
    except AccuracyMismatch as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from error

    timed = np.ascontiguousarray(dataset.test_images[: args.batch_size])
    timings: list[RoundTiming] = []
    try:
        for round_index, sequence in enumerate(schedule):
            for position, name in enumerate(sequence):
                for runtime in runtime_order(round_index):
                    p50, _p95, throughput, threads = _time_predict(
                        predictors[name][runtime],
                        timed,
                        args.batch_size,
                        args.warmup,
                        args.repeats,
                        runtime=runtime,
                    )
                    timings.append(
                        RoundTiming(round_index, position, name, runtime, p50, throughput, threads)
                    )
            print(f"finished round {round_index + 1} of {args.rounds}", flush=True)
        write_rounds_csv(args.output_dir / "rounds.csv", timings)
        required = args.quality_floor * baseline_accuracy
        results = []
        for runtime in RUNTIMES:
            throughputs = {name: [] for name in ROW_NAMES}
            for timing in timings:
                if timing.runtime == runtime:
                    throughputs[timing.name].append(timing.throughput_per_s)
            results.append(summarize_runtime(runtime, throughputs, accuracies, required))
    except Exception as error:
        write_rounds_csv(args.output_dir / "rounds.csv", timings)
        (args.output_dir / "failed.txt").write_text(f"wrote {len(timings)} finished timings\n")
        print(error, file=sys.stderr)
        raise SystemExit(1) from error

    threads = {timing.runtime: timing.threads for timing in timings}
    hardware = (
        f"{machine_description()}. "
        f"NumPy timed loop: {threads['numpy']}. "
        f"PyTorch timed loop: {threads['torch']}."
    )
    report = render_report(
        results,
        baseline_accuracy=baseline_accuracy,
        floor=args.quality_floor,
        hardware=hardware,
        rounds=args.rounds,
        batch_size=args.batch_size,
        warmup=args.warmup,
        iterations=args.repeats,
    )
    (args.output_dir / "report.md").write_text(report)
    if args.publish is not None:
        args.publish.mkdir(parents=True, exist_ok=True)
        (args.publish / "transformer-choice-repeat.md").write_text(report)
    print(conclusion(results), flush=True)
    print(f"wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
