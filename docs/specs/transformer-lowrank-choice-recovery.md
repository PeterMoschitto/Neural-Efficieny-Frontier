# Transformer recovery after low-rank of the floor choice, specification

This file is pinned before the run. The low-rank-of-choice notes timed explicit FFN factors of `ffn prune 30% + recover` with **no recovery after factoring**. Both factor fractions missed the 0.8657 floor: 0.8614 at 0.5 and 0.8137 at 0.25. The NumPy-only note looked faster than the float choice; the dual-kernel re-time did not. This experiment asks whether a second 400-step recovery, run on the factored parameters, brings either miss back over the floor, and whether a recovered factored row is then faster than `ffn prune 30% + recover` on this NumPy path.

The frozen baseline is unchanged: `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, test accuracy **0.8744**. The floor stays `0.99 * 0.8744 = 0.865656`, reported as 0.8657. The published transformer grid, the low-rank-of-choice notes, and the earlier dual-kernel notes are not rewritten.

## What is recovered

Start from the frozen baseline. Prune 30% of each FFN, then recover for **400** Adam steps, learning rate `0.001`, batch 128, seed 0, on the same 55,000 training images as the published grid. That recovered net is the floor choice. Replace each remaining dense FFN map with explicit thin SVD factors from `docs/specs/transformer-ffn-factors.md`. Then recover the factored net for another **400** Adam steps with the same optimizer settings. Recovery updates the stored factors, LayerNorm, attention, and classifier weights. Shapes, ranks, FLOPs, and stored bytes stay the unrecovered factored values.

Two factor fractions:

- `ffn low-rank 0.5 of ffn prune 30% + recover + recover`
- `ffn low-rank 0.25 of ffn prune 30% + recover + recover`

GELU stays only after the expand pair. There is no GELU between the two factors of one matrix. Attention projections, patch embed, and the classifier stay dense.

## Rows in this run

This run measures, in one process:

- `baseline`
- `ffn prune 30% + recover` — 400 steps. NumPy accuracy must lie within 0.0001 of the published accuracy 0.8688
- `ffn low-rank 0.5 of ffn prune 30% + recover` — unrecovered factors. NumPy accuracy must lie within 0.0001 of the published accuracy 0.8614
- `ffn low-rank 0.5 of ffn prune 30% + recover + recover`
- `ffn low-rank 0.25 of ffn prune 30% + recover` — unrecovered factors. NumPy accuracy must lie within 0.0001 of the published accuracy 0.8137
- `ffn low-rank 0.25 of ffn prune 30% + recover + recover`

## Shapes

The recovered prune-30% net keeps 4 heads in both blocks. FFN expand width is 90 in both blocks. Residual width stays 64 and head width stays 16. FLOPs stay 2147072. Float stored bytes stay 498160.

After factoring, and after the second recovery, ranks, FLOPs, and stored bytes stay:

| Fraction | Rank per map | FLOPs | Stored bytes |
| --- | ---: | ---: | ---: |
| 0.5 | 32 | 2033920 | 472560 |
| 0.25 | 16 | 1698816 | 393200 |

Each factored FFN stores four maps with activations `(identity, gelu, identity, identity)`.

## Measurement protocol

NumPy float64 on CPU. Batch 64, 20 discarded warmups, 100 timed iterations, one BLAS thread when the runtime allows it. Accuracy and agreement use the full test set. Throughput is timed examples divided by the sum of the timed durations.

## Choice for this experiment

Among rows in this run whose test accuracy is at least the floor, choose the highest throughput. The floor is not lowered. `docs/report/transformer.md` keeps its published choice. This note reports whether either recovered factored row clears the floor and whether it is faster than `ffn prune 30% + recover` measured in the same run.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- `ffn prune 30% + recover` accuracy outside 0.8688 ± 0.0001
- Unrecovered low-rank 0.5 accuracy outside 0.8614 ± 0.0001
- Unrecovered low-rank 0.25 accuracy outside 0.8137 ± 0.0001
- A missing row, or a row whose name order differs from the pinned list
- A recovered float row whose FFN expand width is not 90, FLOPs are not 2147072, or float bytes are not 498160
- A low-rank row whose FFN is still two dense maps, or whose GELU sits between paired factors
- A low-rank 0.5 row (recovered or not) whose FLOPs are not 2033920 or whose stored bytes are not 472560
- A low-rank 0.25 row (recovered or not) whose FLOPs are not 1698816 or whose stored bytes are not 393200
- Residual width other than 64
- Either recovery budget other than 400
- One configuration throws. Finished rows are written and the process exits with an error

`pytest` covers the pinned recovery budgets, the row names, the kept shapes, the published-accuracy gates, and that a second recovery of a tiny factored prune-30% net keeps the expected ranks and FLOPs.

```bash
python -m nef.transformer.lowrank_choice_recovery --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-lowrank-choice-recovery/` and, with `--publish`, `docs/report/transformer-lowrank-choice-recovery.md`. That note does not replace the published transformer report, the low-rank-of-choice notes, or the earlier dual-kernel notes.

## Out of this experiment

An 800-step second recovery, INT8 of any recovered combination, PyTorch re-time, GPU timing, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-lowrank-choice-recovery.md`. `ffn prune 30% + recover` repeated 0.8688. Unrecovered factors repeated 0.8614 and 0.8137. After a second 400-step recovery, low-rank 0.5 scored 0.8630 and low-rank 0.25 scored 0.8639; both still miss 0.8657. This run chooses `ffn prune 30% + recover` at 3754.6 examples per second. The published transformer choice is unchanged. Decisions in this file were not changed after those scores.
