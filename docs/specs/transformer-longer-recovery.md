# Transformer longer recovery, specification

This file is pinned before the run. After 400 Adam steps, `head prune 1 + recover` and `head prune 1 + ffn prune 30% + recover` both scored 0.8626, under the 0.8657 floor. On the dual-kernel run the combined row was faster than `ffn prune 30% + recover` on NumPy and on PyTorch. This experiment asks whether 800 recovery steps can bring either near miss up to the floor.

The frozen baseline is unchanged: `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, test accuracy **0.8744**. The floor stays `0.99 * 0.8744 = 0.865656`, reported as 0.8657. The published 400-step transformer grid and its choice are not rewritten.

## What is recovered

Conversions start from the frozen baseline. Head scores and FFN scores are the baseline scores.

- Head prune drops 1 of 4 heads, using `docs/specs/transformer-head-prune.md`.
- The combined conversion drops that head, then prunes 30% of the FFN, using `docs/specs/transformer-head-ffn-prune.md`.
- Recovery is Adam, learning rate `0.001`, batch 128, seed 0, on the same 55,000 training images as the published grid.

The longer budget is **800** steps. That count is fixed before the run. It is not raised again if a row still misses the floor.

## Rows in this run

This run measures, in one process:

- `baseline`
- `ffn prune 30% + recover` — 400 steps, the current floor choice, re-timed here so the comparison is the same process
- `head prune 1 + recover` — 400 steps
- `head prune 1 + recover 800`
- `head prune 1 + ffn prune 30% + recover` — 400 steps
- `head prune 1 + ffn prune 30% + recover 800`

The 400-step rows are reference rows. They do not replace the published transformer table.

## Measurement protocol

NumPy float64 on CPU. Batch 64, 20 discarded warmups, 100 timed iterations, one BLAS thread when the runtime allows it. Accuracy and agreement use the full test set. Throughput is timed examples divided by the sum of the timed durations.

## Choice for this experiment

Among rows in this run whose test accuracy is at least the floor, choose the highest throughput. The floor is not lowered. `docs/report/transformer.md` keeps its 400-step choice. This note reports whether an 800-step row clears the floor and whether it is faster than the 400-step reference measured in the same run.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- A missing row from the list above
- A head-prune row whose head count is not 3
- A combined row whose FFN hidden width is not the width of `ffn prune 30%`
- A combined row whose QKV still has 192 output units
- Residual width other than 64
- The longer budget is not 800, or the reference budget is not 400

`pytest` covers the pinned step counts, the row names, the kept shapes, and that an 800-step recovery keeps those shapes on a tiny net.

```bash
python -m nef.transformer.longer_recovery --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-longer-recovery/` and, with `--publish`, `docs/report/transformer-longer-recovery.md`. That note does not replace `docs/report/transformer.md` or the dual-kernel note.

## Out of this experiment

A step count other than 800, longer recovery of any other conversion, PyTorch re-time, GPU timing, INT8 or low-rank of a recovered net, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-longer-recovery.md`. Both 800-step rows cleared 0.8657. `head prune 1 + ffn prune 30% + recover 800` scored 0.8678 at 3864.4 examples per second, faster than the 400-step reference `ffn prune 30% + recover` at 3755.4 in the same run. The published 400-step transformer choice is unchanged. Decisions in this file were not changed after those scores.
