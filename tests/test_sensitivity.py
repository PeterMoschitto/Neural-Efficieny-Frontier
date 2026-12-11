"""One-layer shapes, the refusal to prune the classifier, and the tolerance words."""

import numpy as np
import pytest

from nef.convert.low_rank import low_rank
from nef.convert.prune import structured_prune
from nef.nn.mlp import dominant_flops, initialize_mlp
from nef.sensitivity.grid import (
    BaselineMismatch,
    SensitivityFailure,
    convert_layer,
    execute_rows,
    require_published_baseline,
    specification_rows,
    tolerance_label,
)
from nef.sensitivity.report import assign_labels, render_report
from nef.bench.protocol import Measurement


def test_the_grid_names_match_the_specification():
    assert [spec.name for spec in specification_rows()] == [
        "prune hidden 128 10%",
        "prune hidden 128 10% + recover",
        "prune hidden 128 20%",
        "prune hidden 128 20% + recover",
        "prune hidden 128 30%",
        "prune hidden 128 30% + recover",
        "prune hidden 64 10%",
        "prune hidden 64 10% + recover",
        "prune hidden 64 20%",
        "prune hidden 64 20% + recover",
        "prune hidden 64 30%",
        "prune hidden 64 30% + recover",
        "low-rank hidden 128 0.5",
        "low-rank hidden 128 0.5 + recover",
        "low-rank hidden 128 0.25",
        "low-rank hidden 128 0.25 + recover",
        "low-rank hidden 64 0.5",
        "low-rank hidden 64 0.5 + recover",
        "low-rank hidden 64 0.25",
        "low-rank hidden 64 0.25 + recover",
        "low-rank classifier 0.5",
        "low-rank classifier 0.5 + recover",
        "low-rank classifier 0.25",
        "low-rank classifier 0.25 + recover",
    ]


@pytest.mark.parametrize(
    ("fraction", "shapes", "flops"),
    [
        (0.1, [(116, 784), (64, 116), (10, 64)], 198016),
        (0.2, [(103, 784), (64, 103), (10, 64)], 175968),
        (0.3, [(90, 784), (64, 90), (10, 64)], 153920),
    ],
)
def test_pruning_only_hidden_128_matches_the_specification(fraction, shapes, flops):
    params = initialize_mlp(0)
    pruned = structured_prune(params, fraction, layer=0)
    assert [tuple(weight.shape) for weight in pruned.weights] == shapes
    assert dominant_flops(pruned) == flops
    assert pruned.weights[2] == pytest.approx(params.weights[2])
    assert params.weights[0].shape == (128, 784)


@pytest.mark.parametrize(
    ("fraction", "shapes", "flops"),
    [
        (0.1, [(128, 784), (58, 128), (10, 58)], 216712),
        (0.2, [(128, 784), (52, 128), (10, 52)], 215056),
        (0.3, [(128, 784), (45, 128), (10, 45)], 213124),
    ],
)
def test_pruning_only_hidden_64_leaves_the_first_matrix(fraction, shapes, flops):
    params = initialize_mlp(0)
    pruned = structured_prune(params, fraction, layer=1)
    assert [tuple(weight.shape) for weight in pruned.weights] == shapes
    assert dominant_flops(pruned) == flops
    assert pruned.weights[0] == pytest.approx(params.weights[0])


def test_the_classifier_cannot_be_pruned():
    params = initialize_mlp(0)
    with pytest.raises(ValueError, match="classifier"):
        structured_prune(params, 0.1, layer=2)


def test_default_pruning_still_shrinks_both_hidden_layers():
    params = initialize_mlp(0)
    pruned = structured_prune(params, 0.2)
    assert [tuple(weight.shape) for weight in pruned.weights] == [(103, 784), (52, 103), (10, 52)]


@pytest.mark.parametrize(
    ("layer", "fraction", "shapes", "activations", "flops"),
    [
        (0, 0.5, [(64, 784), (128, 64), (64, 128), (10, 64)], ("identity", "relu", "relu", "identity"), 134400),
        (0, 0.25, [(32, 784), (128, 32), (64, 128), (10, 64)], ("identity", "relu", "relu", "identity"), 76032),
        (1, 0.5, [(128, 784), (32, 128), (64, 32), (10, 64)], ("relu", "identity", "relu", "identity"), 214272),
        (1, 0.25, [(128, 784), (16, 128), (64, 16), (10, 64)], ("relu", "identity", "relu", "identity"), 208128),
        (2, 0.5, [(128, 784), (64, 128), (5, 64), (10, 5)], ("relu", "relu", "identity", "identity"), 217828),
        (2, 0.25, [(128, 784), (64, 128), (2, 64), (10, 2)], ("relu", "relu", "identity", "identity"), 217384),
    ],
)
def test_factoring_only_one_layer_matches_the_specification(layer, fraction, shapes, activations, flops):
    params = initialize_mlp(0)
    factored = low_rank(params, fraction, layer=layer)
    assert [tuple(weight.shape) for weight in factored.weights] == shapes
    assert factored.activations == activations
    assert dominant_flops(factored) == flops
    untouched = [index for index in range(3) if index != layer]
    # Dense neighbors keep their original values. A factored layer occupies two slots.
    offset = 0
    for index in range(3):
        if index in untouched:
            assert factored.weights[index + offset] == pytest.approx(params.weights[index])
        else:
            offset += 1


def test_a_named_row_does_not_change_another_layer():
    params = initialize_mlp(0)
    spec = next(row for row in specification_rows() if row.name == "prune hidden 64 30%")
    converted = convert_layer(params, spec)
    assert converted.weights[0] == pytest.approx(params.weights[0])
    assert converted.weights[1].shape == (45, 128)


def test_tolerance_words_follow_the_floor():
    required = 0.8739
    assert tolerance_label(0.88, 0.90, required) == "high"
    assert tolerance_label(required, 0.80, required) == "high"
    assert tolerance_label(0.80, 0.88, required) == "medium"
    assert tolerance_label(0.80, 0.85, required) == "low"


def test_a_checkpoint_outside_the_published_accuracy_stops():
    require_published_baseline(0.8827)
    require_published_baseline(0.8827 + 0.0001)
    with pytest.raises(BaselineMismatch, match="0.8827"):
        require_published_baseline(0.8800)


def test_a_failed_row_keeps_the_earlier_rows_and_names_itself():
    rows = specification_rows()[:3]

    def convert(spec):
        if spec.name.endswith("20%"):
            raise RuntimeError("stopped")
        return spec.name

    with pytest.raises(SensitivityFailure, match="20%") as caught:
        execute_rows(rows, convert)
    assert caught.value.finished == ["prune hidden 128 10%", "prune hidden 128 10% + recover"]


def test_the_report_names_the_label_and_keeps_the_floor():
    specs = [row for row in specification_rows() if "hidden 64 10%" in row.name]

    def measurement(name: str, accuracy: float) -> Measurement:
        return Measurement(
            name=name,
            accuracy=accuracy,
            agreement=0.9,
            loss=0.3,
            parameters=1,
            stored_bytes=8,
            flops=216712,
            activation_bytes=8,
            latency_p50_s=0.0002,
            latency_p95_s=0.0003,
            throughput_per_s=1000.0,
            batch_size=64,
            repeats=100,
            blas_threads="BLAS threads openblas=1",
        )

    scored = assign_labels(
        specs,
        [measurement(specs[0].name, 0.80), measurement(specs[1].name, 0.90)],
        required_accuracy=0.8739,
    )
    text = render_report(
        scored,
        baseline_accuracy=0.8827,
        required_accuracy=0.8739,
        floor=0.99,
        hardware="cpu",
        batch_size=64,
        warmup=20,
        repeats=100,
    )
    assert "medium" in text
    assert "The floor stayed at 0.8739." in text
    assert scored[0].label == "medium"
    assert np.isfinite(scored[0].measurement.accuracy)


def test_the_report_records_recovery_that_falls_below_the_floor():
    specs = [row for row in specification_rows() if row.name.startswith("low-rank hidden 128 0.5")]

    def measurement(name: str, accuracy: float) -> Measurement:
        return Measurement(
            name=name,
            accuracy=accuracy,
            agreement=0.9,
            loss=0.3,
            parameters=1,
            stored_bytes=8,
            flops=134400,
            activation_bytes=8,
            latency_p50_s=0.0002,
            latency_p95_s=0.0003,
            throughput_per_s=1000.0,
            batch_size=64,
            repeats=100,
            blas_threads="BLAS threads openblas=1",
        )

    scored = assign_labels(
        specs,
        [measurement(specs[0].name, 0.88), measurement(specs[1].name, 0.86)],
        required_accuracy=0.8739,
    )
    text = render_report(
        scored,
        baseline_accuracy=0.8827,
        required_accuracy=0.8739,
        floor=0.99,
        hardware="cpu",
        batch_size=64,
        warmup=20,
        repeats=100,
    )
    assert scored[0].label == "high"
    assert "below the floor" in text
    assert "The label stays high" in text
