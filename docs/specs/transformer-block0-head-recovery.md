# Transformer block-0 head recovery, specification

This file is pinned before the run. After 400 Adam steps, `block 0 head prune 1 + recover` scored 0.8644, under the 0.8657 floor. The dual-kernel re-time assigned that pair the same low label. One dropped head in block 1 recovered to 0.8678 and cleared the floor. This experiment asks whether 800 recovery steps can bring the block-0 near miss up to the floor.

The frozen baseline is unchanged: `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, test accuracy **0.8744**. The floor stays `0.99 * 0.8744 = 0.865656`, reported as 0.8657. The published transformer grid, the sensitivity notes, and the earlier 800-step notes are not rewritten.

## What is recovered

The conversion starts from the frozen baseline. Head scores are the baseline scores of block 0 only. Block 1 stays at 4 heads. Both FFNs stay at width 128. Residual width stays 64 and head width stays 16.

- `prune_heads_block` drops the lowest-scoring head of block 0, using the score in `docs/specs/transformer-sensitivity.md`.
- Recovery is Adam, learning rate `0.001`, batch 128, seed 0, on the same 55,000 training images as the published grid.

The reference budget is **400** steps. The longer budget is **800** steps. That count is fixed before the run. It is not raised again if the row still misses the floor.

## Rows in this run

This run measures, in one process:

- `baseline`
- `ffn prune 30% + recover` — 400 steps, the 400-step floor choice, re-timed here so the comparison is the same process
- `block 0 head prune 1 + recover` — 400 steps. NumPy accuracy must lie within 0.0001 of the published sensitivity accuracy 0.8644
- `block 0 head prune 1 + recover 800`

The 400-step rows are reference rows. They do not replace the published transformer table or the sensitivity table.

## Shapes

`block 0 head prune 1` keeps 3 heads in block 0 and 4 heads in block 1. Block 0 fused QKV is `(144, 64)` and `W_o` is `(64, 48)`. Block 1 stays `(192, 64)` and `(64, 64)`. FLOPs are 2320064. Stored bytes are 543440. Recovery must keep those shapes.

## Measurement protocol

NumPy float64 on CPU. Batch 64, 20 discarded warmups, 100 timed iterations, one BLAS thread when the runtime allows it. Accuracy and agreement use the full test set. Throughput is timed examples divided by the sum of the timed durations.

## Choice for this experiment

Among rows in this run whose test accuracy is at least the floor, choose the highest throughput. The floor is not lowered. `docs/report/transformer.md` keeps its 400-step choice. This note reports whether the 800-step row clears the floor and whether it is faster than the 400-step reference measured in the same run.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- `block 0 head prune 1 + recover` accuracy outside 0.8644 ± 0.0001
- A missing row, or a row whose name order differs from the pinned list
- A block-0 head-prune row whose block 0 is not 3 heads, or whose block 1 is not 4 heads
- A block-0 head-prune row whose block 0 QKV still has 192 output units
- An FFN width other than 128
- Residual width other than 64
- FLOPs or stored bytes on a block-0 head-prune row that differ from 2320064 and 543440
- The longer budget is not 800, or the reference budget is not 400
- One configuration throws. Finished rows are written and the process exits with an error

`pytest` covers the pinned step counts, the row names, the kept shapes, and that an 800-step recovery keeps those shapes on a tiny net.

```bash
python -m nef.transformer.block0_head_recovery --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-block0-head-recovery/` and, with `--publish`, `docs/report/transformer-block0-head-recovery.md`. That note does not replace `docs/report/transformer.md` or `docs/report/transformer-sensitivity.md`.

## Out of this experiment

A step count other than 800, longer recovery of any other site, both-blocks head prune, PyTorch re-time, GPU timing, INT8 or low-rank of the recovered net, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-block0-head-recovery.md`. `block 0 head prune 1 + recover` repeated 0.8644. `block 0 head prune 1 + recover 800` scored 0.8716 at 2877.7 examples per second and cleared 0.8657. It is slower than the same-run reference `ffn prune 30% + recover` at 3773.2. This run chooses `ffn prune 30% + recover`. The published transformer choice is unchanged. Decisions in this file were not changed after those scores.
