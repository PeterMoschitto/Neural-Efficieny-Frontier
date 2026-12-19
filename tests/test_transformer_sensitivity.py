"""One-site transformer sensitivity: names, shapes, counts, and labels."""

from __future__ import annotations

import numpy as np
import pytest

from nef.transformer.convert import prune_ffn_block, prune_heads_block, recover
from nef.transformer.model import (
    block_n_heads,
    dominant_flops,
    initialize_transformer,
    parameter_bytes,
    predict,
)
from nef.transformer.sensitivity import (
    ROW_NAMES,
    assign_labels,
    require_sensitivity_shapes,
    specification_rows,
    tolerance_label,
)
from nef.transformer.convert import TransformerConfiguration
from nef.bench.protocol import Measurement


def test_sensitivity_row_names_match_the_specification():
    assert list(ROW_NAMES) == [
        "baseline",
        "block 0 ffn prune 10%",
        "block 0 ffn prune 10% + recover",
        "block 0 ffn prune 20%",
        "block 0 ffn prune 20% + recover",
        "block 0 ffn prune 30%",
        "block 0 ffn prune 30% + recover",
        "block 1 ffn prune 10%",
        "block 1 ffn prune 10% + recover",
        "block 1 ffn prune 20%",
        "block 1 ffn prune 20% + recover",
        "block 1 ffn prune 30%",
        "block 1 ffn prune 30% + recover",
        "block 0 head prune 1",
        "block 0 head prune 1 + recover",
        "block 1 head prune 1",
        "block 1 head prune 1 + recover",
    ]


@pytest.mark.parametrize(
    ("fraction", "kept", "flops", "nbytes"),
    [
        (0.1, 116, 2425600, 564208),
        (0.2, 103, 2369024, 550792),
        (0.3, 90, 2312448, 537376),
    ],
)
def test_ffn_prune_changes_one_block(fraction, kept, flops, nbytes):
    params = initialize_transformer(seed=0)
    for block_index in (0, 1):
        pruned = prune_ffn_block(params, block_index, fraction)
        other = 1 - block_index
        assert pruned.blocks[block_index].ffn.weights[0].shape[0] == kept
        assert pruned.blocks[other].ffn.weights[0].shape[0] == 128
        assert dominant_flops(pruned) == flops
        assert parameter_bytes(pruned) == nbytes
        assert pruned.blocks[block_index].w_qkv.shape == params.blocks[block_index].w_qkv.shape


def test_head_prune_changes_one_block():
    params = initialize_transformer(seed=1)
    for block_index in (0, 1):
        pruned = prune_heads_block(params, block_index, 1)
        other = 1 - block_index
        assert block_n_heads(pruned.blocks[block_index]) == 3
        assert block_n_heads(pruned.blocks[other]) == 4
        assert pruned.blocks[block_index].w_qkv.shape == (144, 64)
        assert pruned.blocks[other].w_qkv.shape == (192, 64)
        assert pruned.blocks[block_index].ffn.weights[0].shape[0] == 128
        assert dominant_flops(pruned) == 2320064
        assert parameter_bytes(pruned) == 543440
        images = np.random.default_rng(2).random((2, 784))
        assert predict(images, pruned).shape == (2, 10)


def test_one_block_recovery_keeps_the_pruned_shapes():
    params = initialize_transformer(seed=3)
    pruned = prune_ffn_block(params, 0, 0.3)
    rng = np.random.default_rng(4)
    images = rng.random((16, 784))
    labels = rng.integers(0, 10, size=16)
    recovered = recover(pruned, images, labels, steps=2, batch_size=8)
    assert recovered.blocks[0].ffn.weights[0].shape[0] == 90
    assert recovered.blocks[1].ffn.weights[0].shape[0] == 128
    headed = prune_heads_block(params, 1, 1)
    recovered_heads = recover(headed, images, labels, steps=2, batch_size=8)
    assert block_n_heads(recovered_heads.blocks[0]) == 4
    assert block_n_heads(recovered_heads.blocks[1]) == 3


def test_shape_gate_rejects_a_both_blocks_prune():
    params = initialize_transformer(seed=5)
    configs = []
    for spec in specification_rows():
        if spec.method == "baseline":
            converted = params
        elif spec.method == "ffn":
            converted = prune_ffn_block(params, spec.block_index, spec.fraction)
        else:
            converted = prune_heads_block(params, spec.block_index, 1)
        configs.append(TransformerConfiguration(spec.name, converted))
    both = prune_ffn_block(prune_ffn_block(params, 0, 0.3), 1, 0.3)
    configs[5] = TransformerConfiguration("block 0 ffn prune 30%", both)
    with pytest.raises(SystemExit, match="FFN widths"):
        require_sensitivity_shapes(params, configs)


def test_labels_follow_the_floor():
    assert tolerance_label(0.8700, 0.8600, 0.8657) == "high"
    assert tolerance_label(0.8600, 0.8660, 0.8657) == "medium"
    assert tolerance_label(0.8600, 0.8620, 0.8657) == "low"


def _measurement(name: str, accuracy: float) -> Measurement:
    return Measurement(
        name=name,
        accuracy=accuracy,
        agreement=1.0,
        loss=0.0,
        parameters=1,
        stored_bytes=1,
        flops=1,
        activation_bytes=0,
        latency_p50_s=0.0,
        latency_p95_s=0.0,
        throughput_per_s=1.0,
        batch_size=64,
        repeats=1,
        blas_threads="test",
    )


def test_assign_labels_covers_each_pair():
    rows = [_measurement("baseline", 0.8744)]
    for spec in specification_rows():
        if spec.method == "baseline":
            continue
        rows.append(_measurement(spec.name, 0.8700 if not spec.recover else 0.8710))
    labels = assign_labels(rows, 0.8657)
    assert labels["block 0 ffn prune 10%"] == "high"
    assert labels["block 1 head prune 1 + recover"] == "high"
    assert "baseline" not in labels
