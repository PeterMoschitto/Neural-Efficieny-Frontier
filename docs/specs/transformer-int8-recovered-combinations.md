# Transformer INT8 of recovered head and FFN combinations, specification

This file is pinned before the run. INT8 of the floor choice `ffn prune 30% + recover` is already measured. Several other recovered combinations also clear the 0.8657 floor, and none of those nets has been quantized. This experiment asks whether dequant INT8 or scaled INT8 of those recovered combinations keeps the floor, and whether either path is faster than the same-run float row.

The frozen baseline is unchanged: `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, test accuracy **0.8744**. The floor stays `0.99 * 0.8744 = 0.865656`, reported as 0.8657. The published transformer grid, the INT8-of-choice notes, and the earlier combination notes are not rewritten.

## What is quantized

Each combination is rebuilt from the frozen baseline with the same conversions and the same recovery budget that first published its recovered accuracy. Head scores and FFN scores are the baseline scores. Recovery is Adam, learning rate `0.001`, batch 128, seed 0, on the same 55,000 training images as the published grid. No recovery runs after quantization.

Quantization is the weight-only, per-output-channel INT8 path from `docs/specs/transformer-int8-scaled.md`. Class token, position table, LayerNorm scales/biases, and linear biases stay float64. Activations stay float64. Softmax and GELU are unchanged. Factored FFN nets stay out of this path: `quantize_transformer` accepts dense two-map FFNs only.

Two INT8 paths for each recovered combination:

- `int8 of <recovered name>` — dequant to float, then the ordinary float matmul
- `int8 scaled of <recovered name>` — `(x @ codes.astype(float64).T) * scale + bias`

## Combinations in this run

A recovered combination is included when its published recovered accuracy is at least 0.8657 and its FFN maps are dense.

| Recovered row | Recovery | Published accuracy | Source note |
| --- | ---: | ---: | --- |
| `head prune 1 + ffn prune 30% + recover 800` | 800 | 0.8678 | `docs/report/transformer-longer-recovery.md` |
| `block 0 head prune 1 + block 1 ffn prune 30% + recover` | 400 | 0.8663 | `docs/report/transformer-block0-head-block1-ffn.md` |
| `block 1 head prune 1 + block 1 ffn prune 30% + recover` | 400 | 0.8692 | `docs/report/transformer-block1-head-block1-ffn.md` |
| `block 0 head prune 1 + block 0 ffn prune 30% + recover 800` | 800 | 0.8731 | `docs/report/transformer-combination-longer-recovery.md` |
| `block 1 head prune 1 + block 0 ffn prune 30% + recover 800` | 800 | 0.8738 | `docs/report/transformer-combination-longer-recovery.md` |

These recovered rows are left out:

- `ffn prune 30% + recover` — already quantized in the INT8-of-choice notes. It is re-timed here as the float reference only.
- Any recovered row whose published accuracy misses 0.8657, including the 400-step combination misses.
- Factored rows, including the 800-step low-rank recoveries of the floor choice.
- Single-site recovered rows. This run quantizes combinations of a head drop and an FFN prune.

## Rows in this run

This run measures, in one process:

- `baseline`
- `ffn prune 30% + recover` — 400 steps. NumPy accuracy must lie within 0.0001 of the published accuracy 0.8688
- the five recovered combinations above. Each NumPy accuracy must lie within 0.0001 of the published accuracy in the table
- dequant INT8 and scaled INT8 of each of those five recovered nets

The float combination rows are references. They do not replace the published combination tables.

## Shapes

`head prune 1 + ffn prune 30% + recover 800` keeps 3 heads in both blocks. FFN expand width is 90 in both blocks. FLOPs stay 1831552. Float stored bytes stay 431856.

Each one-block combination keeps 3 heads in the pruned block and 4 heads in the other block. The pruned FFN keeps width 90. The other FFN stays at width 128. FLOPs stay 2154688. Float stored bytes stay 504224.

Residual width stays 64 and head width stays 16. Recovery must keep those shapes. A dequant INT8 row keeps the float FLOPs and the float byte count of its recovered net. A scaled INT8 row keeps those FLOPs and stores int8 codes plus float64 scales and biases for the quantized matrices.

## Measurement protocol

NumPy float64 on CPU. Batch 64, 20 discarded warmups, 100 timed iterations, one BLAS thread when the runtime allows it. Accuracy and agreement use the full test set. Throughput is timed examples divided by the sum of the timed durations.

## Choice for this experiment

Among rows in this run whose test accuracy is at least the floor, choose the highest throughput. The floor is not lowered. `docs/report/transformer.md` keeps its published choice. This note reports whether either INT8 path of a recovered combination clears the floor and whether it is faster than `ffn prune 30% + recover` measured in the same run.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- `ffn prune 30% + recover` accuracy outside 0.8688 ± 0.0001
- A recovered combination accuracy outside its published value ± 0.0001
- A missing row, or a row whose name order differs from the pinned list
- A both-blocks combination whose head count is not 3 in both blocks, or whose FFN width is not 90
- A one-block combination whose pruned block is not 3 heads, or whose other block is not 4 heads
- A one-block combination whose pruned FFN width is not 90, or whose other FFN width is not 128
- Residual width other than 64
- FLOPs other than the pinned count on a recovered or INT8 row
- Float stored bytes other than the pinned count on a float recovered row or a dequant INT8 row
- A scaled INT8 row that stores float-expanded weights instead of int8 codes
- A scaled INT8 row whose stored bytes are not below the float byte count of that recovered net
- Recovery steps other than 400 or 800, as pinned for that row
- A factored FFN on any row in this run
- One configuration throws. Finished rows are written and the process exits with an error

`pytest` covers the pinned recovery budgets, the row names, the kept shapes, the published-accuracy gates, and that INT8 of a tiny recovered combination keeps the pruned head count and FFN width.

```bash
python -m nef.transformer.int8_recovered_combinations --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-int8-recovered-combinations/` and, with `--publish`, `docs/report/transformer-int8-recovered-combinations.md`. That note does not replace the published transformer report, the INT8-of-choice notes, or the earlier combination notes.

## Out of this experiment

INT8 of a factored net, INT8 of a single-site recovered row, INT8 of a recovered combination that still misses the floor, a new recovery budget, PyTorch re-time, GPU timing, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-int8-recovered-combinations.md`. The five recovered combinations repeated their published accuracies. Both INT8 paths of every combination cleared 0.8657. This run chooses `int8 of head prune 1 + ffn prune 30% + recover 800`, accuracy 0.8685, at 3831.0 examples per second, faster than the same-run float reference `ffn prune 30% + recover` at 3767.9. Scaled INT8 of that net stored 78496 bytes and measured 3735.0/s. The published transformer choice is unchanged. Decisions in this file were not changed after those scores.
