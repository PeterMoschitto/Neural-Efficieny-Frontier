# Transformer combination longer recovery, specification

This file is pinned before the run. After 400 Adam steps, two combination rows still miss the 0.8657 floor. `block 0 head prune 1 + block 0 ffn prune 30% + recover` scored 0.8648. `block 1 head prune 1 + block 0 ffn prune 30% + recover` scored 0.8642. Both misses held on the dual-kernel re-times. This experiment asks whether 800 recovery steps can bring either miss up to the floor.

The frozen baseline is unchanged: `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, test accuracy **0.8744**. The floor stays `0.99 * 0.8744 = 0.865656`, reported as 0.8657. The published transformer grid, the sensitivity notes, the earlier 800-step notes, and the 400-step combination notes are not rewritten.

## What is recovered

Each combination starts from the frozen baseline. Head scores and FFN scores are the baseline scores.

- `block 0 head prune 1 + block 0 ffn prune 30%` drops the lowest-scoring head of block 0, then prunes 30% of the block-0 FFN, using the conversions in `docs/specs/transformer-block0-head-block0-ffn.md`.
- `block 1 head prune 1 + block 0 ffn prune 30%` drops the lowest-scoring head of block 1, then prunes 30% of the block-0 FFN, using the conversions in `docs/specs/transformer-block1-head-block0-ffn.md`.
- Head prune runs before FFN prune. The opposite order keeps the same units.
- Recovery is Adam, learning rate `0.001`, batch 128, seed 0, on the same 55,000 training images as the published grid. The 800-step recovery starts from the converted net. It does not continue from the 400-step recovered weights.

The reference budget is **400** steps. The longer budget is **800** steps. That count is fixed before the run. It is not raised again if a row still misses the floor.

## Rows in this run

This run measures, in one process:

- `baseline`
- `ffn prune 30% + recover` — 400 steps, the 400-step floor choice, re-timed here so the comparison is the same process
- `block 0 head prune 1 + block 0 ffn prune 30% + recover` — 400 steps. NumPy accuracy must lie within 0.0001 of the published block-0 same-block accuracy 0.8648
- `block 0 head prune 1 + block 0 ffn prune 30% + recover 800`
- `block 1 head prune 1 + block 0 ffn prune 30% + recover` — 400 steps. NumPy accuracy must lie within 0.0001 of the published mixed-site accuracy 0.8642
- `block 1 head prune 1 + block 0 ffn prune 30% + recover 800`

The 400-step rows are reference rows. They do not replace the published combination tables.

## Shapes

The block-0 same-block net keeps 3 heads in block 0 and 4 heads in block 1. Block 0 fused QKV is `(144, 64)` and `W_o` is `(64, 48)`. Block 1 stays `(192, 64)` and `(64, 64)`. Block 0 FFN width is 90. Block 1 FFN width stays 128.

The mixed-site net keeps 4 heads in block 0 and 3 heads in block 1. Block 0 stays `(192, 64)` and `(64, 64)`. Block 1 fused QKV is `(144, 64)` and `W_o` is `(64, 48)`. Block 0 FFN width is 90. Block 1 FFN width stays 128.

Both combinations have 2154688 FLOPs and 504224 stored bytes. Residual width stays 64 and head width stays 16. Recovery must keep those shapes.

## Measurement protocol

NumPy float64 on CPU. Batch 64, 20 discarded warmups, 100 timed iterations, one BLAS thread when the runtime allows it. Accuracy and agreement use the full test set. Throughput is timed examples divided by the sum of the timed durations.

## Choice for this experiment

Among rows in this run whose test accuracy is at least the floor, choose the highest throughput. The floor is not lowered. `docs/report/transformer.md` keeps its 400-step choice. This note reports whether an 800-step row clears the floor and whether it is faster than the 400-step reference measured in the same run.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- `block 0 head prune 1 + block 0 ffn prune 30% + recover` accuracy outside 0.8648 ± 0.0001
- `block 1 head prune 1 + block 0 ffn prune 30% + recover` accuracy outside 0.8642 ± 0.0001
- A missing row, or a row whose name order differs from the pinned list
- A block-0 same-block row whose block 0 is not 3 heads, or whose block 1 is not 4 heads
- A block-0 same-block row whose block 0 QKV still has 192 output units
- A mixed-site row whose block 0 is not 4 heads, or whose block 1 is not 3 heads
- A mixed-site row whose block 1 QKV still has 192 output units
- A combination row whose block 0 FFN width is not 90, or whose block 1 FFN width is not 128
- Residual width other than 64
- FLOPs or stored bytes on a combination row that differ from 2154688 and 504224
- The longer budget is not 800, or the reference budget is not 400
- One configuration throws. Finished rows are written and the process exits with an error

`pytest` covers the pinned step counts, the row names, the kept shapes, the published-accuracy gates, and that an 800-step recovery keeps those shapes on a tiny net.

```bash
python -m nef.transformer.combination_longer_recovery --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-combination-longer-recovery/` and, with `--publish`, `docs/report/transformer-combination-longer-recovery.md`. That note does not replace the 400-step combination reports or the earlier 800-step notes.

## Out of this experiment

A step count other than 800, longer recovery of a combination that already cleared the floor, both-blocks head prune, PyTorch re-time, GPU timing, INT8 or low-rank of a recovered net, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-combination-longer-recovery.md`. `block 0 head prune 1 + block 0 ffn prune 30% + recover` repeated 0.8648. The 800-step row scored 0.8731 at 3248.1 examples per second and cleared 0.8657. `block 1 head prune 1 + block 0 ffn prune 30% + recover` repeated 0.8642. The 800-step row scored 0.8738 at 3319.9 examples per second and cleared 0.8657. Both 800-step rows stayed slower than the same-run reference `ffn prune 30% + recover` at 3751.1. This run chooses `ffn prune 30% + recover`. The published transformer choice is unchanged. Decisions in this file were not changed after those scores.
