# Transformer INT8 of the floor choice, specification

This file is pinned before the run. The published transformer grid and every dual-kernel re-time choose `ffn prune 30% + recover` under the 0.8657 floor. That grid already timed INT8 of `ffn prune 20% + recover`. It did not ask whether INT8 of the floor choice itself keeps the floor, or whether the storage win becomes a speed win on this NumPy path.

The frozen baseline is unchanged: `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, test accuracy **0.8744**. The floor stays `0.99 * 0.8744 = 0.865656`, reported as 0.8657. The published transformer grid and the earlier INT8 notes are not rewritten.

## What is quantized

Start from the frozen baseline. Prune 30% of each FFN, then recover for **400** Adam steps, learning rate `0.001`, batch 128, seed 0, on the same 55,000 training images as the published grid. That recovered net is the floor choice. Quantize its weights with the weight-only, per-output-channel INT8 path from `docs/specs/transformer-int8-scaled.md`.

Two INT8 paths:

- `int8 of ffn prune 30% + recover` — dequant to float, then the ordinary float matmul
- `int8 scaled of ffn prune 30% + recover` — `(x @ codes.astype(float64).T) * scale + bias`

Class token, position table, LayerNorm scales/biases, and linear biases stay float64. Activations stay float64. Softmax and GELU are unchanged. No new recovery is run after quantization.

## Rows in this run

This run measures, in one process:

- `baseline`
- `ffn prune 30% + recover` — 400 steps. NumPy accuracy must lie within 0.0001 of the published accuracy 0.8688
- `int8 of ffn prune 30% + recover`
- `int8 scaled of ffn prune 30% + recover`

## Shapes

The recovered prune-30% net keeps 4 heads in both blocks. FFN expand width is 90 in both blocks. Residual width stays 64 and head width stays 16. FLOPs stay 2147072. Float stored bytes stay 498160. The dequant INT8 row keeps those FLOPs and that float byte count. The scaled INT8 row keeps those FLOPs and stores int8 codes plus float64 scales and biases for the quantized matrices.

## Measurement protocol

NumPy float64 on CPU. Batch 64, 20 discarded warmups, 100 timed iterations, one BLAS thread when the runtime allows it. Accuracy and agreement use the full test set. Throughput is timed examples divided by the sum of the timed durations.

## Choice for this experiment

Among rows in this run whose test accuracy is at least the floor, choose the highest throughput. The floor is not lowered. `docs/report/transformer.md` keeps its published choice. This note reports whether either INT8 path of the floor choice clears the floor and whether it is faster than `ffn prune 30% + recover` measured in the same run.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- `ffn prune 30% + recover` accuracy outside 0.8688 ± 0.0001
- A missing row, or a row whose name order differs from the pinned list
- A recovered or INT8 row whose FFN expand width is not 90
- Residual width other than 64
- FLOPs other than 2147072 on the recovered or INT8 rows
- Float stored bytes other than 498160 on the float recovered row or the dequant INT8 row
- A scaled INT8 row that stores float-expanded weights instead of int8 codes
- Recovery steps other than 400
- One configuration throws. Finished rows are written and the process exits with an error

`pytest` covers the pinned recovery budget, the row names, the kept shapes, the published-accuracy gate, and that INT8 of a tiny recovered net keeps the prune-30% FFN width.

```bash
python -m nef.transformer.int8_choice --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-int8-choice/` and, with `--publish`, `docs/report/transformer-int8-choice.md`. That note does not replace the published transformer report or the earlier INT8 notes.

## Out of this experiment

Low-rank of the recovered choice, INT8 of any other recovered combination, a new recovery budget, PyTorch re-time, GPU timing, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-int8-choice.md`. `ffn prune 30% + recover` repeated 0.8688. Both INT8 paths scored 0.8691 and cleared 0.8657. Dequant measured 3540.1 examples per second. Scaled measured 3579.0 and stored 88224 bytes. Both were faster than the same-run float choice at 3417.8. This run chooses `int8 scaled of ffn prune 30% + recover`. The published transformer choice is unchanged. Decisions in this file were not changed after those scores.
