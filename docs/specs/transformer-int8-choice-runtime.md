# Transformer INT8 of the floor choice PyTorch runtime, specification

This file is pinned before the run. The INT8-of-choice note timed four rows in NumPy only. On that run, `ffn prune 30% + recover` repeated 0.8688. Both INT8 paths scored 0.8691 and cleared the 0.8657 floor. Dequant measured 3540.1 examples per second. Scaled measured 3579.0 and stored 88224 bytes. That run chose `int8 scaled of ffn prune 30% + recover`. Both INT8 paths were faster than the same-run float choice at 3417.8. This experiment times the same four rows under NumPy and PyTorch in one process, so that clear and that ranking are not NumPy-only results.

PyTorch is still not the system under study for the math. Weights come from the NumPy checkpoint and the same conversions and recovery budget as `docs/specs/transformer-int8-choice.md`. No recovery runs after quantization.

## Pinned inputs

| Item | Value |
| --- | --- |
| Checkpoint | `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, seed 0 |
| Data | Official Fashion-MNIST |
| Rows | The four names in `docs/specs/transformer-int8-choice.md`, in that order |
| Recovery | Adam, learning rate 0.001, batch 128, seed 0, 400 steps before quantization |
| Baseline test accuracy | NumPy float64 re-score. Must lie within 0.0001 of 0.8744 or the command exits |
| Published NumPy accuracies | Each row's NumPy accuracy must lie within 0.0001 of the INT8-of-choice report: 0.8744, 0.8688, 0.8691, 0.8691 |
| Quality floor | 0.99 of the re-scored baseline accuracy, reported as 0.8657 |
| Timing | Batch 64, 20 discarded warmups, 100 timed iterations. NumPy first, then PyTorch, serially per row |
| Threads | One BLAS thread for NumPy when the runtime allows it. `torch.set_num_threads(1)` for the PyTorch timed loop |
| Device | CPU only. CUDA stays unused |
| Dtype | float64 for float and dequant paths. Scaled INT8 keeps int8 codes and float64 scales, biases, and activations |

## What each runtime times

NumPy uses the same predict paths as the INT8-of-choice note. PyTorch builds a float64 forward from the same converted parameters. The dequant path copies the dequantized float weights into that forward. The scaled path multiplies by the int8 codes and applies the float scale after the product, matching `predict_scaled`. Accuracy on NumPy and PyTorch must agree within absolute 1e-12 for every row. A larger gap fails the run.

## Choice under the floor

Each runtime picks the highest throughput among these four rows whose test accuracy is at least the floor. The floor is not lowered. If the two choices differ, that difference is the result. `docs/report/transformer-int8-choice.md`, `docs/report/transformer.md`, and the earlier dual-kernel notes are not rewritten.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- A NumPy accuracy outside 0.0001 of the published INT8-of-choice accuracy for that row
- A missing row, or a row whose name order differs from the pinned list
- A recovered or INT8 row whose FFN expand width is not 90
- Residual width other than 64
- FLOPs other than 2147072 on the recovered or INT8 rows
- Float stored bytes other than 498160 on the float recovered row or the dequant INT8 row
- A scaled INT8 row that stores float-expanded weights instead of int8 codes
- Recovery steps other than 400
- Any NumPy and PyTorch accuracy gap above 1e-12
- CUDA selected when a CPU device was required
- One row throws. Finished rows are written and the process exits with an error

`pytest` covers the pinned row list and the published-accuracy gate, without a full Fashion-MNIST timing.

```bash
pip install -e ".[parity]"
python -m nef.transformer.int8_choice_runtime --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-int8-choice-runtime/` and, with `--publish`, `docs/report/transformer-int8-choice-runtime.md`. That note does not replace the NumPy INT8-of-choice report or the earlier dual-kernel notes.

## Out of this experiment

Low-rank of the recovered choice, INT8 of any other recovered combination, a new recovery budget, GPU timing, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-int8-choice-runtime.md`. Both runtimes chose **int8 of ffn prune 30% + recover**, accuracy 0.8691. NumPy measured 3496.1 examples per second. PyTorch measured 10794.6. Both INT8 paths cleared 0.8657. Scaled INT8 stayed slower than the float choice on both kernels. The NumPy-only note's scaled choice did not survive this re-time. Decisions in this file were not changed after those scores.
