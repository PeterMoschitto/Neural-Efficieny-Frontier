"""Transformer choice repeat timing schedule and statistics."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nef.transformer.choice_repeat import (
    ROUNDS,
    SYNTHESIS_CHOICE,
    compare,
    conclusion,
    main,
    render_report,
    require_balanced_schedule,
    runtime_order,
    summarize_runtime,
    williams_schedule,
)
from nef.transformer.choice_synthesis import COMBINED_NAME, PUBLISHED_ACCURACY, ROW_NAMES

REQUIRED = 0.99 * 0.8744


def _throughputs(levels: dict[str, float]) -> dict[str, list[float]]:
    drift = np.linspace(0.97, 1.03, ROUNDS)
    return {name: list(levels.get(name, 1000.0) * drift) for name in ROW_NAMES}


def test_schedule_balances_positions_and_adjacency():
    schedule = williams_schedule()
    assert len(schedule) == ROUNDS
    assert schedule == williams_schedule()
    for name in ROW_NAMES:
        for position in range(len(ROW_NAMES)):
            assert sum(sequence[position] == name for sequence in schedule) == 2
    require_balanced_schedule(schedule, ROW_NAMES)


def test_fixed_order_is_rejected():
    with pytest.raises(SystemExit, match="positions"):
        require_balanced_schedule([ROW_NAMES] * ROUNDS, ROW_NAMES)
    rotated = [ROW_NAMES[shift:] + ROW_NAMES[:shift] for shift in range(len(ROW_NAMES))] * 2
    with pytest.raises(SystemExit, match="adjacency"):
        require_balanced_schedule(rotated, ROW_NAMES)


def test_runtime_order_alternates():
    assert runtime_order(0) == ("numpy", "torch")
    assert runtime_order(1) == ("torch", "numpy")


def test_paired_comparison_removes_shared_drift():
    drift = np.array([1.0, 1.2, 0.8, 1.1, 0.9, 1.05, 0.95])
    result = compare("a", "b", 1010 * drift, 1000 * drift)
    assert result.verdict == "faster"
    assert result.ratio == pytest.approx(1.01)
    assert compare("b", "a", 1000 * drift, 1010 * drift).verdict == "slower"


def test_clear_leader_is_confirmed():
    values = _throughputs({SYNTHESIS_CHOICE: 1200.0})
    results = [
        summarize_runtime(runtime, values, PUBLISHED_ACCURACY, REQUIRED)
        for runtime in ("numpy", "torch")
    ]
    assert results[0].top_group == (SYNTHESIS_CHOICE,)
    assert results[0].leader.wins == ROUNDS
    assert f"Both runtimes confirm **{SYNTHESIS_CHOICE}**" in conclusion(results)


def test_overlapping_rows_share_the_top_group():
    values = _throughputs({SYNTHESIS_CHOICE: 1200.0, COMBINED_NAME: 1200.0})
    swing = np.array([1.02, 0.98] * (ROUNDS // 2))
    values[COMBINED_NAME] = list(np.asarray(values[COMBINED_NAME]) * swing)
    results = [
        summarize_runtime(runtime, values, PUBLISHED_ACCURACY, REQUIRED)
        for runtime in ("numpy", "torch")
    ]
    assert set(results[0].top_group) == {SYNTHESIS_CHOICE, COMBINED_NAME}
    text = conclusion(results)
    assert "Rows in both top groups" in text
    assert "does not confirm a single transformer choice" in text
    report = render_report(
        results,
        baseline_accuracy=0.8744,
        floor=0.99,
        hardware="test host",
        rounds=ROUNDS,
        batch_size=64,
        warmup=20,
        iterations=100,
    )
    assert "## NumPy" in report and "## PyTorch" in report
    assert "not distinguished" in report


def test_rows_below_the_floor_cannot_lead():
    accuracies = dict(PUBLISHED_ACCURACY)
    accuracies[SYNTHESIS_CHOICE] = 0.80
    values = _throughputs({SYNTHESIS_CHOICE: 5000.0, COMBINED_NAME: 1200.0})
    result = summarize_runtime("numpy", values, accuracies, REQUIRED)
    assert result.leader.name == COMBINED_NAME
    assert all(c.right != SYNTHESIS_CHOICE for c in result.comparisons)
    empty = summarize_runtime("numpy", values, accuracies, 0.99)
    assert empty.leader is None
    assert "No row cleared the floor" in conclusion([empty])


def test_invalid_throughput_fails():
    values = _throughputs({})
    values["baseline"][0] = float("nan")
    with pytest.raises(ValueError, match="finite and positive"):
        summarize_runtime("numpy", values, PUBLISHED_ACCURACY, REQUIRED)


def test_publish_requires_the_pinned_protocol(tmp_path):
    with pytest.raises(SystemExit, match="repeats=100"):
        main(["--repeats", "10", "--publish", str(tmp_path)])
    with pytest.raises(SystemExit, match="multiple of 14"):
        main(["--rounds", "7"])
