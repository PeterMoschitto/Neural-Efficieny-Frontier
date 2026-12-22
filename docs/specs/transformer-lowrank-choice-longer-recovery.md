# Transformer longer recovery after low-rank of the floor choice, specification

This file is pinned before the run. After a second 400-step recovery, both factored floor-choice rows still miss the 0.8657 floor. `ffn low-rank 0.5 of ffn prune 30% + recover + recover` scored 0.8630. `ffn low-rank 0.25 of ffn prune 30% + recover + recover` scored 0.8639. Both misses held on the dual-kernel re-time. This experiment asks whether 800 recovery steps after factoring can bring either miss up to the floor.

The frozen baseline is unchanged: `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, test accuracy **0.8744**. The floor stays `0.99 * 0.8744 = 0.865656`, reported as 0.8657. The published transformer grid, the low-rank-of-choice notes, the 400-step post-factor recovery notes, and the earlier dual-kernel notes are not rewritten.

## What is recovered

Start from the frozen baseline. Prune 30% of each FFN, then recover for **400** Adam steps, learning rate `0.001`, batch 128, seed 0, on the same 55,000 training images as the published grid. That recovered net is the floor choice. Replace each remaining dense FFN map with explicit thin SVD factors from `docs/specs/transformer-ffn-factors.md`. Then recover the factored net.

The reference budget is **400** steps after factoring. The longer budget is **800** steps after factoring. That count is fixed before the run. It is not raised again if a row still misses the floor. The 800-step recovery starts from the factored net. It does not continue from the 400-step post-factor recovered weights. The first recovery, after the prune and before factoring, stays 400 steps.

Optimizer settings stay Adam, learning rate `0.001`, batch 128, seed 0. Recovery updates the stored factors, LayerNorm, attention, and classifier weights. Shapes, ranks, FLOPs, and stored bytes stay the unrecovered factored values.

Two factor fractions:

- `ffn low-rank 0.5 of ffn prune 30% + recover + recover 800`
- `ffn low-rank 0.25 of ffn prune 30% + recover + recover 800`

GELU stays only after the expand pair. There is no GELU between the two factors of one matrix. Attention projections, patch embed, and the classifier stay dense.

## Rows in this run

This run measures, in one process:

- `baseline`
- `ffn prune 30% + recover` — 400 steps. NumPy accuracy must lie within 0.0001 of the published accuracy 0.8688
- `ffn low-rank 0.5 of ffn prune 30% + recover` — unrecovered factors. NumPy accuracy must lie within 0.0001 of the published accuracy 0.8614
- `ffn low-rank 0.5 of ffn prune 30% + recover + recover` — 400 steps after factoring. NumPy accuracy must lie within 0.0001 of the published accuracy 0.8630
- `ffn low-rank 0.5 of ffn prune 30% + recover + recover 800`
- `ffn low-rank 0.25 of ffn prune 30% + recover` — unrecovered factors. NumPy accuracy must lie within 0.0001 of the published accuracy 0.8137
- `ffn low-rank 0.25 of ffn prune 30% + recover + recover` — 400 steps after factoring. NumPy accuracy must lie within 0.0001 of the published accuracy 0.8639
- `ffn low-rank 0.25 of ffn prune 30% + recover + recover 800`

The 400-step rows are reference rows. They do not replace the published post-factor recovery table.

## Shapes

The recovered prune-30% net keeps 4 heads in both blocks. FFN expand width is 90 in both blocks. Residual width stays 64 and head width stays 16. FLOPs stay 2147072. Float stored bytes stay 498160.

After factoring, and after either post-factor recovery budget, ranks, FLOPs, and stored bytes stay:

| Fraction | Rank per map | FLOPs | Stored bytes |
| --- | ---: | ---: | ---: |
| 0.5 | 32 | 2033920 | 472560 |
| 0.25 | 16 | 1698816 | 393200 |

Each factored FFN stores four maps with activations `(identity, gelu, identity, identity)`.

## Measurement protocol

NumPy float64 on CPU. Batch 64, 20 discarded warmups, 100 timed iterations, one BLAS thread when the runtime allows it. Accuracy and agreement use the full test set. Throughput is timed examples divided by the sum of the timed durations.

## Choice for this experiment

Among rows in this run whose test accuracy is at least the floor, choose the highest throughput. The floor is not lowered. `docs/report/transformer.md` keeps its published choice. This note reports whether an 800-step recovered factored row clears the floor and whether it is faster than `ffn prune 30% + recover` measured in the same run.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- `ffn prune 30% + recover` accuracy outside 0.8688 ± 0.0001
- Unrecovered low-rank 0.5 accuracy outside 0.8614 ± 0.0001
- 400-step recovered low-rank 0.5 accuracy outside 0.8630 ± 0.0001
- Unrecovered low-rank 0.25 accuracy outside 0.8137 ± 0.0001
- 400-step recovered low-rank 0.25 accuracy outside 0.8639 ± 0.0001
- A missing row, or a row whose name order differs from the pinned list
- A recovered float row whose FFN expand width is not 90, FLOPs are not 2147072, or float bytes are not 498160
- A low-rank row whose FFN is still two dense maps, or whose GELU sits between paired factors
- A low-rank 0.5 row (recovered or not, either budget) whose FLOPs are not 2033920 or whose stored bytes are not 472560
- A low-rank 0.25 row (recovered or not, either budget) whose FLOPs are not 1698816 or whose stored bytes are not 393200
- Residual width other than 64
- The first recovery budget other than 400, the reference post-factor budget other than 400, or the longer post-factor budget other than 800
- One configuration throws. Finished rows are written and the process exits with an error

`pytest` covers the pinned step counts, the row names, the kept shapes, the published-accuracy gates, and that an 800-step post-factor recovery of a tiny factored prune-30% net keeps the expected ranks and FLOPs.

```bash
python -m nef.transformer.lowrank_choice_longer_recovery --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-lowrank-choice-longer-recovery/` and, with `--publish`, `docs/report/transformer-lowrank-choice-longer-recovery.md`. That note does not replace the 400-step post-factor recovery report, the published transformer report, or the earlier dual-kernel notes.

## Out of this experiment

A step count other than 800, INT8 of any recovered combination, PyTorch re-time, GPU timing, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-lowrank-choice-longer-recovery.md`. `ffn prune 30% + recover` repeated 0.8688. The 400-step recovered factors repeated 0.8630 and 0.8639. After 800 steps from the factored nets, low-rank 0.5 scored 0.8743 at 3648.5 examples per second and cleared 0.8657, staying slower than the float choice. Low-rank 0.25 scored 0.8683 at 3747.7 examples per second, cleared 0.8657, and was faster than `ffn prune 30% + recover` at 3727.2 in this run. This run chooses `ffn low-rank 0.25 of ffn prune 30% + recover + recover 800`. The published transformer choice is unchanged. Decisions in this file were not changed after those scores.
