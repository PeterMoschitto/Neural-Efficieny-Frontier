# Transformer INT8 of recovered single-site rows, specification

This file is pinned before the run. INT8 of the floor choice and of the recovered head-and-FFN combinations is already measured. Several recovered one-site rows also clear the 0.8657 floor, and those nets have not been quantized. Two 800-step head recoveries also cleared a 400-step miss and have not been quantized. This experiment asks whether dequant INT8 or scaled INT8 of those recovered nets keeps the floor, and whether either path is faster than the same-run float row.

The frozen baseline is unchanged: `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, test accuracy **0.8744**. The floor stays `0.99 * 0.8744 = 0.865656`, reported as 0.8657. The published transformer grid, the sensitivity notes, the INT8-of-choice notes, and the INT8 recovered-combination notes are not rewritten.

## What is quantized

Each recovered row is rebuilt from the frozen baseline with the same conversion and the same recovery budget that first published its recovered accuracy. Head scores and FFN scores are the baseline scores. Recovery is Adam, learning rate `0.001`, batch 128, seed 0, on the same 55,000 training images as the published grid. No recovery runs after quantization.

Quantization is the weight-only, per-output-channel INT8 path from `docs/specs/transformer-int8-scaled.md`. Class token, position table, LayerNorm scales/biases, and linear biases stay float64. Activations stay float64. Softmax and GELU are unchanged. Factored FFN nets stay out of this path: `quantize_transformer` accepts dense two-map FFNs only.

Two INT8 paths for each recovered net:

- `int8 of <recovered name>` — dequant to float, then the ordinary float matmul
- `int8 scaled of <recovered name>` — `(x @ codes.astype(float64).T) * scale + bias`

## Recovered rows in this run

A recovered row is included when its published recovered accuracy is at least 0.8657 and its FFN maps are dense.

| Recovered row | Recovery | Published accuracy | FLOPs | Float bytes | Source note |
| --- | ---: | ---: | ---: | ---: | --- |
| `block 0 ffn prune 10% + recover` | 400 | 0.8728 | 2425600 | 564208 | `docs/report/transformer-sensitivity.md` |
| `block 0 ffn prune 20% + recover` | 400 | 0.8727 | 2369024 | 550792 | `docs/report/transformer-sensitivity.md` |
| `block 0 ffn prune 30% + recover` | 400 | 0.8691 | 2312448 | 537376 | `docs/report/transformer-sensitivity.md` |
| `block 1 ffn prune 10% + recover` | 400 | 0.8721 | 2425600 | 564208 | `docs/report/transformer-sensitivity.md` |
| `block 1 ffn prune 20% + recover` | 400 | 0.8742 | 2369024 | 550792 | `docs/report/transformer-sensitivity.md` |
| `block 1 ffn prune 30% + recover` | 400 | 0.8722 | 2312448 | 537376 | `docs/report/transformer-sensitivity.md` |
| `block 1 head prune 1 + recover` | 400 | 0.8678 | 2320064 | 543440 | `docs/report/transformer-sensitivity.md` |
| `block 0 head prune 1 + recover 800` | 800 | 0.8716 | 2320064 | 543440 | `docs/report/transformer-block0-head-recovery.md` |
| `head prune 1 + recover 800` | 800 | 0.8714 | 2162304 | 510288 | `docs/report/transformer-longer-recovery.md` |

`head prune 1 + recover 800` drops one head in both blocks. It is included because that 800-step recovery is what first cleared the floor, and that net has not been quantized.

These rows are left out:

- `ffn prune 30% + recover` — already quantized in the INT8-of-choice notes. It is re-timed here as the float reference only.
- `block 0 head prune 1 + recover` — published recovered accuracy 0.8644 still misses the floor.
- Unrecovered one-site rows, even when the unrecovered accuracy already clears the floor. This run quantizes the recovered net.
- Factored rows, including the 800-step low-rank recoveries of the floor choice.
- Recovered head-and-FFN combinations. Those were quantized in the INT8 recovered-combination notes.
- Both-blocks FFN prune rows other than the float reference. `int8 of ffn prune 20% + recover` is already on the published transformer grid.

## Rows in this run

This run measures, in one process:

- `baseline`
- `ffn prune 30% + recover` — 400 steps. NumPy accuracy must lie within 0.0001 of the published accuracy 0.8688
- the nine recovered rows above, in the table order. Each NumPy accuracy must lie within 0.0001 of the published accuracy in the table
- dequant INT8 and scaled INT8 of each of those nine recovered nets

That is 29 rows. The float recovered rows are references. They do not replace the published sensitivity tables or the longer-recovery notes.

## Shapes

A one-block FFN prune keeps 4 heads in both blocks. The pruned block keeps FFN width 116, 103, or 90 for 10%, 20%, or 30%. The other FFN stays at width 128. FLOPs and float stored bytes stay at the counts in the table.

`block 1 head prune 1 + recover` keeps 4 heads in block 0 and 3 heads in block 1. Both FFNs stay at width 128.

`block 0 head prune 1 + recover 800` keeps 3 heads in block 0 and 4 heads in block 1. Both FFNs stay at width 128.

`head prune 1 + recover 800` keeps 3 heads in both blocks. Both FFNs stay at width 128.

Residual width stays 64 and head width stays 16. Recovery must keep those shapes. A dequant INT8 row keeps the float FLOPs and the float byte count of its recovered net. A scaled INT8 row keeps those FLOPs and stores int8 codes plus float64 scales and biases for the quantized matrices.

## Measurement protocol

NumPy float64 on CPU. Batch 64, 20 discarded warmups, 100 timed iterations, one BLAS thread when the runtime allows it. Accuracy and agreement use the full test set. Throughput is timed examples divided by the sum of the timed durations.

## Choice for this experiment

Among rows in this run whose test accuracy is at least the floor, choose the highest throughput. The floor is not lowered. `docs/report/transformer.md` keeps its published choice. This note reports whether either INT8 path of a recovered single-site row or of either 800-step head recovery clears the floor and whether it is faster than `ffn prune 30% + recover` measured in the same run.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- `ffn prune 30% + recover` accuracy outside 0.8688 ± 0.0001
- A recovered row accuracy outside its published value ± 0.0001
- A missing row, or a row whose name order differs from the pinned list
- A one-block FFN prune whose pruned width is not the pinned width, or whose other FFN width is not 128
- A one-block head drop whose pruned block is not 3 heads, or whose other block is not 4 heads
- `head prune 1 + recover 800` whose head count is not 3 in both blocks
- Residual width other than 64
- FLOPs other than the pinned count on a recovered or INT8 row
- Float stored bytes other than the pinned count on a float recovered row or a dequant INT8 row
- A scaled INT8 row that stores float-expanded weights instead of int8 codes
- A scaled INT8 row whose stored bytes are not below the float byte count of that recovered net
- Recovery steps other than 400 or 800, as pinned for that row
- A factored FFN on any row in this run
- One configuration throws. Finished rows are written and the process exits with an error

`pytest` covers the pinned recovery budgets, the row names, the kept shapes, the published-accuracy gates, and that INT8 of a tiny recovered one-site net keeps the pruned width or head count.

```bash
python -m nef.transformer.int8_recovered_single_site --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-int8-recovered-single-site/` and, with `--publish`, `docs/report/transformer-int8-recovered-single-site.md`. That note does not replace the published transformer report, the sensitivity notes, the INT8-of-choice notes, or the INT8 recovered-combination notes.

## Out of this experiment

INT8 of a factored net, INT8 of an unrecovered one-site row, INT8 of a recovered row that still misses the floor, a new recovery budget, PyTorch re-time, GPU timing, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-int8-recovered-single-site.md`. The nine recovered rows repeated their published accuracies. Both INT8 paths of every recovered net cleared 0.8657. Every quantized row stayed slower than the same-run float reference `ffn prune 30% + recover` at 3756.4/s, so this run chooses that float reference at 0.8688. The fastest quantized row was `int8 of block 0 ffn prune 30% + recover` at 0.8689 and 3308.4/s. The published transformer choice is unchanged. Decisions in this file were not changed after those scores.
