# Transformer INT8 of factored rows, specification

This file is pinned before the run. INT8 of the dense recovered rows that clear the 0.8657 floor is already measured. The current quantizer accepts dense two-map FFNs only, so the factored rows have not been quantized. Four factored rows already clear the floor. This experiment extends the weight-only INT8 path to explicit thin factors, then asks whether dequant INT8 or scaled INT8 of those recovered factored nets keeps the floor, and whether either path is faster than the same-run float row.

The earlier handoff named three of those rows. The published transformer table also has `ffn low-rank 0.5 + recover` at 0.8667, which is a recovered factored net that clears the floor. This run includes that row as well.

The frozen baseline is unchanged: `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, test accuracy **0.8744**. The floor stays `0.99 * 0.8744 = 0.865656`, reported as 0.8657. The published transformer grid, the low-rank-of-choice notes, the INT8 notes, and the dual-kernel notes are not rewritten.

## What is quantized

Each factored row is rebuilt from the frozen baseline with the same conversion and the same recovery budget that first published its recovered accuracy. Recovery is Adam, learning rate `0.001`, batch 128, seed 0, on the same 55,000 training images as the published grid. No recovery runs after quantization.

Quantization stays weight-only, symmetric, and per-output-channel. Every 2-D weight is quantized, including each thin factor. Class token, position table, LayerNorm scales/biases, and linear biases stay float64. Activations stay float64. Softmax and GELU are unchanged. GELU stays only after the expand pair. There is no GELU between the two factors of one matrix.

The dequant path expands each factor back to float and runs the ordinary factored forward. The scaled path multiplies by the int8 codes of each factor and applies the float scale after that product. A dequant row keeps four FFN maps. It does not reconstruct a dense map from the factors.

Two INT8 paths for each recovered factored net:

- `int8 of <recovered name>` — dequant to float, then the ordinary float matmul
- `int8 scaled of <recovered name>` — `(x @ codes.astype(float64).T) * scale + bias` on each quantized map

Dense two-map INT8 stays the existing path. The float reference is `ffn prune 30% + recover`. INT8 of that dense choice is already measured and is not re-measured here.

## Factored rows in this run

A factored row is included when its published recovered accuracy is at least 0.8657.

| Recovered row | How it is built | Published accuracy | FLOPs | Float bytes | Source note |
| --- | --- | ---: | ---: | ---: | --- |
| `ffn low-rank 0.5 + recover` | Factor the baseline at 0.5, then 400 steps | 0.8667 | 2199296 | 512080 | `docs/report/transformer.md` |
| `ffn prune 20% + low-rank 0.5 + recover` | Prune 20%, factor at 0.5, then 400 steps | 0.8658 | 2090496 | 486080 | `docs/report/transformer.md` |
| `ffn low-rank 0.5 of ffn prune 30% + recover + recover 800` | Prune 30%, recover 400, factor at 0.5, then 800 steps | 0.8743 | 2033920 | 472560 | `docs/report/transformer-lowrank-choice-longer-recovery.md` |
| `ffn low-rank 0.25 of ffn prune 30% + recover + recover 800` | Prune 30%, recover 400, factor at 0.25, then 800 steps | 0.8683 | 1698816 | 393200 | `docs/report/transformer-lowrank-choice-longer-recovery.md` |

These rows are left out:

- `ffn prune 30% + recover` — already quantized. It is re-timed here as the float reference only.
- Factored rows whose published recovered accuracy still misses the floor, including the 400-step post-factor recoveries of the floor choice and `ffn low-rank 0.25 + recover` at 0.8628.
- Unrecovered factored rows, even if a later recovery of the same factors clears the floor.
- Partially factored FFNs. The four included rows store four maps in each block.

The 800-step post-factor recovery starts from the factored net. It does not continue from the 400-step post-factor recovered weights. The first recovery, after the prune and before factoring, stays 400 steps.

## Rows in this run

This run measures, in one process:

- `baseline`
- `ffn prune 30% + recover` — 400 steps. NumPy accuracy must lie within 0.0001 of the published accuracy 0.8688
- the four recovered factored rows above, in the table order. Each NumPy accuracy must lie within 0.0001 of the published accuracy in the table
- dequant INT8 and scaled INT8 of each of those four recovered factored nets

That is 14 rows. The float factored rows are references. They do not replace the published transformer table or the longer post-factor recovery note.

## Shapes

Every factored row keeps 4 heads in both blocks. Residual width stays 64 and head width stays 16. Each block stores four FFN maps with activations `(identity, gelu, identity, identity)`.

| Row | Expand width | Rank per map | FLOPs | Float bytes |
| --- | ---: | ---: | ---: | ---: |
| `ffn low-rank 0.5 + recover` | 128 | 32 | 2199296 | 512080 |
| `ffn prune 20% + low-rank 0.5 + recover` | 103 | 32 | 2090496 | 486080 |
| `ffn low-rank 0.5 of ffn prune 30% + recover + recover 800` | 90 | 32 | 2033920 | 472560 |
| `ffn low-rank 0.25 of ffn prune 30% + recover + recover 800` | 90 | 16 | 1698816 | 393200 |

Recovery and dequant INT8 must keep those shapes. A dequant INT8 row keeps the float FLOPs and the float byte count of its recovered net. A scaled INT8 row keeps those FLOPs and stores int8 codes plus float64 scales and biases for every quantized map, including the thin factors.

## Measurement protocol

NumPy float64 on CPU. Batch 64, 20 discarded warmups, 100 timed iterations, one BLAS thread when the runtime allows it. Accuracy and agreement use the full test set. Throughput is timed examples divided by the sum of the timed durations.

## Choice for this experiment

Among rows in this run whose test accuracy is at least the floor, choose the highest throughput. The floor is not lowered. `docs/report/transformer.md` keeps its published choice. This note reports whether either INT8 path of a recovered factored row clears the floor and whether it is faster than `ffn prune 30% + recover` measured in the same run.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- `ffn prune 30% + recover` accuracy outside 0.8688 ± 0.0001
- A recovered factored row accuracy outside its published value ± 0.0001
- A missing row, or a row whose name order differs from the pinned list
- A factored row whose FFN is not four maps, or whose GELU sits between paired factors
- A factored row whose expand width or rank differs from the pinned table
- Residual width other than 64
- FLOPs other than the pinned count on a factored or INT8 factored row
- Float stored bytes other than the pinned count on a float factored row or a dequant INT8 factored row
- A dequant INT8 factored row that stores a dense two-map FFN
- A scaled INT8 row that stores float-expanded weights instead of int8 codes
- A scaled INT8 row whose stored bytes are not below the float byte count of that recovered net
- Recovery steps other than the pinned budget for that row
- One configuration throws. Finished rows are written and the process exits with an error

`pytest` covers dense INT8 still matching the existing scaled path, factored quantization keeping four maps, scaled INT8 of a tiny factored net matching its dequant forward, the pinned row names, and the published-accuracy gate.

```bash
python -m nef.transformer.int8_factored --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-int8-factored/` and, with `--publish`, `docs/report/transformer-int8-factored.md`. That note does not replace the published transformer report, the low-rank notes, or the earlier INT8 notes.

## Out of this experiment

INT8 of a factored row that still misses the floor, INT8 of an unrecovered factored row, a new recovery budget, PyTorch re-time, GPU timing, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-int8-factored.md`. The four float factored rows repeated their published accuracies. Both INT8 paths of every factored net cleared 0.8657. This run chooses **int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800**, accuracy 0.8678, at 3756.6 examples per second. That row is faster than the same-run float reference `ffn prune 30% + recover` at 3745.2/s. Scaled INT8 of that net scored 0.8678, stored 76064 bytes, and measured 3603.3/s. The other quantized factored rows cleared the floor and stayed slower than the float reference. The published transformer table is unchanged. Decisions in this file were not changed after those scores.
