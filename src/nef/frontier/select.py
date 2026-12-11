"""Which measured configurations are on the frontier, and which one clears the floor.

Higher accuracy and higher throughput are both better. A point is on the
Pareto frontier when no other point is at least as good on both and strictly
better on one. The quality-floor choice is separate: among configurations
whose accuracy is at least ``floor`` times the baseline accuracy, pick the
highest throughput. If none qualify, the floor stays where it was and the
closest configuration is reported beside that fact.
"""

from __future__ import annotations

from dataclasses import dataclass

from nef.bench.protocol import Measurement


@dataclass(frozen=True)
class Selection:
    """The floor that was applied, the winner if one exists, and the closest miss."""

    floor: float
    required_accuracy: float
    chosen: Measurement | None
    closest: Measurement | None


def pareto_frontier(measurements: list[Measurement]) -> list[Measurement]:
    """Return the non-dominated configurations, in the input order."""
    frontier = []
    for row in measurements:
        if not any(_dominates(other, row) for other in measurements if other is not row):
            frontier.append(row)
    return frontier


def select_under_floor(
    measurements: list[Measurement],
    baseline_accuracy: float,
    floor: float,
    objective: str = "throughput",
) -> Selection:
    """Pick the fastest configuration that keeps ``floor`` of the baseline accuracy."""
    if objective != "throughput":
        raise ValueError(f"the only objective in version 1 is throughput, got {objective}")
    if not 0.0 < floor <= 1.0:
        raise ValueError(f"quality floor must lie in (0, 1], got {floor}")
    if not measurements:
        raise ValueError("selection needs at least one measurement")
    required = floor * baseline_accuracy
    eligible = [row for row in measurements if row.accuracy + 1e-12 >= required]
    if not eligible:
        closest = max(measurements, key=lambda row: (row.accuracy, row.throughput_per_s))
        return Selection(floor, required, None, closest)
    chosen = max(eligible, key=lambda row: (row.throughput_per_s, row.accuracy))
    return Selection(floor, required, chosen, None)


def _dominates(candidate: Measurement, other: Measurement) -> bool:
    better_or_equal = (
        candidate.throughput_per_s >= other.throughput_per_s
        and candidate.accuracy >= other.accuracy
    )
    strictly_better = (
        candidate.throughput_per_s > other.throughput_per_s
        or candidate.accuracy > other.accuracy
    )
    return better_or_equal and strictly_better
