# Transformer block-1 head plus block-0 FFN prune, specification

This file is pinned before the run. One-site sensitivity found that pruning 30% of the block-0 FFN scored 0.8529 and recovered to 0.8691 after 400 steps, which cleared the 0.8657 floor. Dropping one head in block 1 recovered to 0.8678 after 400 steps and cleared the floor. The earlier mixed-site cut put a block-0 head drop with a block-1 FFN prune; after recovery it cleared the floor and stayed slower than `ffn prune 30% + recover`. The block-0 same-block cut, one head drop plus a 30% FFN prune in block 0, recovered to 0.8648 and missed the floor on both kernels. This experiment combines the two cuts that have not been timed together: drop one head in block 1, prune 30% of the block-0 FFN, and recover for 400 steps.

The frozen baseline is unchanged: `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, test accuracy **0.8744**. The floor stays `0.99 * 0.8744 = 0.865656`, reported as 0.8657. The published transformer grid, the sensitivity notes, the 800-step notes, the earlier mixed-site notes, and the same-block notes are not rewritten.

## What is combined

Both scores come from the frozen baseline.

- Drop the lowest-scoring head of block 1 with `prune_heads_block`. Block 0 stays at 4 heads.
- Then prune 30% of the block-0 FFN with `prune_ffn_block`. Block 1 keeps FFN width 128.
- Head prune scores `W_o`. FFN prune scores the columns of the project map. The two conversions touch different blocks, so the kept head and the kept FFN units are the same units the separate one-site conversions keep.
- Apply head prune first, then FFN prune. The opposite order keeps the same units and the same shapes.

Recovery is Adam, learning rate `0.001`, batch 128, seed 0, on the same 55,000 training images as the published grid. The budget is **400** steps. It is not raised to 800 in this experiment if the recovered row misses the floor.

## Rows in this run

This run measures, in one process:

- `baseline`
- `ffn prune 30% + recover` — 400 steps, the 400-step floor choice, re-timed here so the comparison is the same process
- `block 0 ffn prune 30%` — NumPy accuracy must lie within 0.0001 of the published sensitivity accuracy 0.8529
- `block 1 head prune 1 + recover` — 400 steps. NumPy accuracy must lie within 0.0001 of the published sensitivity accuracy 0.8678
- `block 1 head prune 1 + block 0 ffn prune 30%`
- `block 1 head prune 1 + block 0 ffn prune 30% + recover`

The reference rows do not replace the published transformer table or the sensitivity table.

## Shapes

The combined net keeps 4 heads in block 0 and 3 heads in block 1. Block 0 fused QKV stays `(192, 64)` and `W_o` stays `(64, 64)`. Block 1 is `(144, 64)` and `(64, 48)`. Block 0 FFN width is 90. Block 1 FFN width stays 128. Residual width stays 64 and head width stays 16. FLOPs are 2154688. Stored bytes are 504224. Those FLOPs are below either one-site cut alone, and above the both-blocks row `ffn prune 30%` at 2147072. Recovery must keep those shapes.

## Measurement protocol

NumPy float64 on CPU. Batch 64, 20 discarded warmups, 100 timed iterations, one BLAS thread when the runtime allows it. Accuracy and agreement use the full test set. Throughput is timed examples divided by the sum of the timed durations.

## Choice for this experiment

Among rows in this run whose test accuracy is at least the floor, choose the highest throughput. The floor is not lowered. `docs/report/transformer.md` keeps its 400-step choice. This note reports whether the combined rows clear the floor and whether either is faster than the same-run reference `ffn prune 30% + recover`.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- `block 0 ffn prune 30%` accuracy outside 0.8529 ± 0.0001
- `block 1 head prune 1 + recover` accuracy outside 0.8678 ± 0.0001
- A missing row, or a row whose name order differs from the pinned list
- A combined row whose block 0 is not 4 heads, or whose block 1 is not 3 heads
- A combined row whose block 1 QKV still has 192 output units
- A combined row whose block 0 FFN width is not 90, or whose block 1 FFN width is not 128
- Residual width other than 64
- FLOPs or stored bytes on a combined row that differ from 2154688 and 504224
- Recovery budget other than 400
- One configuration throws. Finished rows are written and the process exits with an error

`pytest` covers the pinned row names, the combined shapes, the FLOP and byte counts, the published-accuracy gates, and that a 400-step recovery keeps those shapes on a tiny net.

```bash
python -m nef.transformer.block1_head_block0_ffn --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-block1-head-block0-ffn/` and, with `--publish`, `docs/report/transformer-block1-head-block0-ffn.md`. That note does not replace `docs/report/transformer.md` or `docs/report/transformer-sensitivity.md`.

## Out of this experiment

An 800-step recovery, both-blocks head prune, PyTorch re-time, GPU timing, INT8 or low-rank of the combined net, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-block1-head-block0-ffn.md`. The combined row scored 0.8326 before recovery and 0.8642 after 400 steps. The recovered row still misses 0.8657, at 3320.2 examples per second. This run chooses `ffn prune 30% + recover` at 3666.7. The published transformer choice is unchanged. Decisions in this file were not changed after those scores. Recovery was not raised to 800 steps.
