"""Pareto dominance, the quality floor, and the latency summary."""

from pathlib import Path

import numpy as np
import pytest

from nef.bench.protocol import (
    Measurement,
    measure,
    predict_configuration,
    retained_activation_bytes,
    summarize_latencies,
)
from nef.convert.grid import Configuration, build_configurations
from nef.frontier.report import render_report, write_frontier_plot
from nef.frontier.select import pareto_frontier, select_under_floor
from nef.nn.mlp import MLPParameters, dominant_flops, forward, initialize_parameters


def _row(name: str, accuracy: float, throughput: float) -> Measurement:
    return Measurement(
        name=name,
        accuracy=accuracy,
        agreement=1.0,
        loss=0.0,
        parameters=1,
        stored_bytes=8,
        flops=2,
        activation_bytes=8,
        latency_p50_s=0.1,
        latency_p95_s=0.2,
        throughput_per_s=throughput,
        batch_size=1,
        repeats=1,
        blas_threads="test",
    )


def test_throughput_divides_timed_examples_by_the_sum_of_timed_iterations():
    times = [1.0, 2.0, 3.0, 4.0]
    median, tail, throughput = summarize_latencies(times, batch_size=10)
    assert median == 2.5
    assert throughput == pytest.approx(4.0)
    assert tail == pytest.approx(float(np.percentile(times, 95)))


def test_summarize_rejects_an_empty_or_negative_sample():
    with pytest.raises(ValueError, match="at least one"):
        summarize_latencies([], batch_size=10)
    with pytest.raises(ValueError, match="non-negative"):
        summarize_latencies([0.1, -0.2], batch_size=10)


def test_retained_activation_bytes_follow_the_shapes():
    params = MLPParameters(
        (np.zeros((2, 3)), np.zeros((2, 2))),
        (np.zeros(2), np.zeros(2)),
    )
    # batch 4: input 3, first pre-activation 2, first post-activation 2, last pre-activation 2.
    assert retained_activation_bytes(params, batch_size=4) == (4 * 3 + 4 * 2 + 4 * 2 + 4 * 2) * 8


def test_a_point_worse_on_both_axes_leaves_the_frontier():
    slow = _row("slow", 0.5, 1.0)
    fast = _row("fast", 0.9, 10.0)
    mid = _row("mid", 0.8, 5.0)
    assert [row.name for row in pareto_frontier([slow, fast, mid])] == ["fast"]


def test_a_real_tradeoff_keeps_both_points():
    accurate = _row("accurate", 0.9, 5.0)
    faster = _row("faster", 0.8, 10.0)
    assert {row.name for row in pareto_frontier([accurate, faster])} == {"accurate", "faster"}


def test_equal_points_do_not_dominate_each_other():
    first = _row("first", 0.9, 5.0)
    second = _row("second", 0.9, 5.0)
    assert {row.name for row in pareto_frontier([first, second])} == {"first", "second"}


def test_the_choice_is_the_fastest_row_that_clears_the_floor():
    rows = [
        _row("baseline", 0.90, 10.0),
        _row("small", 0.895, 50.0),
        _row("tiny", 0.80, 100.0),
    ]
    selection = select_under_floor(rows, baseline_accuracy=0.90, floor=0.99)
    assert selection.chosen is not None
    assert selection.chosen.name == "small"
    assert selection.closest is None
    assert selection.required_accuracy == pytest.approx(0.891)
    text = render_report(rows, selection, "cpu", batch_size=64, warmup=20, repeats=100)
    assert "small" in text
    assert "Chosen configuration" in text


def test_the_report_records_when_the_smaller_stored_form_was_slower():
    baseline = _row("baseline", 0.90, 100.0)
    scaled = _row("int8 scaled", 0.90, 80.0)
    selection = select_under_floor([baseline, scaled], baseline_accuracy=0.90, floor=0.99)
    text = render_report([baseline, scaled], selection, "cpu", batch_size=64, warmup=20, repeats=100)
    assert "smaller stored form was slower" in text
    assert "reported test" in text


def test_an_empty_eligible_set_keeps_the_floor():
    rows = [_row("converted", 0.80, 100.0), _row("other", 0.70, 50.0)]
    selection = select_under_floor(rows, baseline_accuracy=0.90, floor=0.99)
    assert selection.chosen is None
    assert selection.closest is not None
    assert selection.closest.name == "converted"
    text = render_report(rows, selection, "cpu", batch_size=64, warmup=20, repeats=100)
    assert "No configuration reached" in text
    assert "converted" in text
    assert "was not changed" in text
    with pytest.raises(ValueError, match="throughput"):
        select_under_floor(rows, baseline_accuracy=0.90, floor=0.99, objective="energy")


def test_measure_matches_a_direct_accuracy_count(tmp_path: Path):
    params = initialize_parameters((4, 3, 2), seed=0)
    config = Configuration("tiny", params)
    rng = np.random.default_rng(0)
    images = rng.random((8, 4))
    labels = rng.integers(0, 2, size=8)
    row = measure(
        config,
        images,
        labels,
        predict_configuration(config),
        batch_size=4,
        warmup=2,
        repeats=5,
    )
    expected = np.mean(np.argmax(forward(images, params).probabilities, axis=1) == labels)
    assert row.accuracy == pytest.approx(expected)
    assert row.agreement == 1.0
    assert row.latency_p50_s <= row.latency_p95_s
    assert row.throughput_per_s > 0
    assert row.flops == dominant_flops(params)
    assert row.repeats == 5
    selection = select_under_floor([row], baseline_accuracy=row.accuracy, floor=1.0)
    plot_path = tmp_path / "frontier.png"
    write_frontier_plot(plot_path, [row], selection)
    assert plot_path.stat().st_size > 0


def test_the_grid_uses_the_fixed_names_and_leaves_the_baseline_alone():
    params = initialize_parameters((4, 3, 2), seed=1)
    before = params.weights[0].copy()
    images = np.random.default_rng(0).random((20, 4))
    labels = np.zeros(20, dtype=np.int64)
    configs = build_configurations(params, images, labels, recovery_steps=1)
    assert [config.name for config in configs] == [
        "baseline",
        "int8 dequant",
        "int8 scaled",
        "prune 10%",
        "prune 10% + recover",
        "prune 20%",
        "prune 20% + recover",
        "prune 30%",
        "prune 30% + recover",
        "low-rank 0.5",
        "low-rank 0.5 + recover",
        "low-rank 0.25",
        "low-rank 0.25 + recover",
        "prune 20% + low-rank 0.5",
        "prune 20% + low-rank 0.5 + recover",
        "int8 of prune 20% + recover",
        "int8 of low-rank 0.5 + recover",
    ]
    assert params.weights[0] == pytest.approx(before)
    assert configs[1].forward_path == "dequant"
    assert configs[2].forward_path == "scaled"
    assert configs[1].int8 is not None
    assert configs[0].int8 is None
