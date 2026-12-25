# Transformer INT8 of factored rows PyTorch runtime, specification

This file is pinned before the run. The INT8 factored note timed 14 rows in NumPy only. On that run both INT8 paths of every recovered factored net cleared the 0.8657 floor. The run chose `int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800` at 0.8678 and 3756.6 examples per second, faster than the same-run float reference `ffn prune 30% + recover` at 3745.2. The margin was 11.4 examples per second. Scaled INT8 of that net scored 0.8678, stored 76064 bytes, and measured 3603.3. This experiment times the same 14 rows under NumPy and PyTorch in one process, so that clear and that ranking are not NumPy-only results.

PyTorch is still not the system under study for the math. Weights come from the NumPy checkpoint and the same conversions, recovery budgets, and quantization as `docs/specs/transformer-int8-factored.md`. No recovery runs after quantization. The dequant path keeps the four FFN maps.

## Pinned inputs

| Item | Value |
| --- | --- |
| Checkpoint | `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, seed 0 |
| Data | Official Fashion-MNIST |
| Rows | The 14 names in `docs/specs/transformer-int8-factored.md`, in that order |
| Recovery | Adam, learning rate 0.001, batch 128, seed 0. 400 steps, or the published budget of that factored row. The 800-step post-factor rows recover 400 steps after the prune, then 800 steps after factoring |
| Baseline test accuracy | NumPy float64 re-score. Must lie within 0.0001 of 0.8744 or the command exits |
| Published NumPy accuracies | Each row's NumPy accuracy must lie within 0.0001 of the INT8 factored report |
| Quality floor | 0.99 of the re-scored baseline accuracy, reported as 0.8657 |
| Timing | Batch 64, 20 discarded warmups, 100 timed iterations. NumPy first, then PyTorch, serially per row |
| Threads | One BLAS thread for NumPy when the runtime allows it. `torch.set_num_threads(1)` for the PyTorch timed loop |
| Device | CPU only. CUDA stays unused |
| Dtype | float64 for float and dequant paths. Scaled INT8 keeps int8 codes and float64 scales, biases, and activations |

Published NumPy accuracies, in row order:

| Row | Accuracy |
| --- | ---: |
| baseline | 0.8744 |
| ffn prune 30% + recover | 0.8688 |
| ffn low-rank 0.5 + recover | 0.8667 |
| int8 of ffn low-rank 0.5 + recover | 0.8660 |
| int8 scaled of ffn low-rank 0.5 + recover | 0.8660 |
| ffn prune 20% + low-rank 0.5 + recover | 0.8658 |
| int8 of ffn prune 20% + low-rank 0.5 + recover | 0.8657 |
| int8 scaled of ffn prune 20% + low-rank 0.5 + recover | 0.8657 |
| ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 | 0.8743 |
| int8 of ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 | 0.8742 |
| int8 scaled of ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 | 0.8742 |
| ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 0.8683 |
| int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 0.8678 |
| int8 scaled of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 0.8678 |

## What each runtime times

NumPy uses the same predict paths as the INT8 factored note. PyTorch builds a float64 forward from the same converted parameters. The dequant path copies the dequantized float weights into that forward and keeps the four FFN maps. The scaled path multiplies by the int8 codes of each factor and applies the float scale after that product, matching `predict_scaled`. GELU stays only after the expand pair. Accuracy on NumPy and PyTorch must agree within absolute 1e-12 for every row. A larger gap fails the run.

## Choice under the floor

Each runtime picks the highest throughput among these 14 rows whose test accuracy is at least the floor. The floor is not lowered. If the two choices differ, that difference is the result. `docs/report/transformer-int8-factored.md`, `docs/report/transformer.md`, and the earlier dual-kernel notes are not rewritten.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- A NumPy accuracy outside 0.0001 of the published INT8 factored accuracy for that row
- A missing row, or a row whose name order differs from the pinned list
- A factored row whose FFN is not four maps, or whose GELU sits between paired factors
- A factored row whose expand width or rank differs from the pinned factored table
- Residual width other than 64
- FLOPs other than the pinned count on a factored or INT8 factored row
- Float stored bytes other than the pinned count on a float factored row or a dequant INT8 factored row
- A dequant INT8 factored row that stores a dense two-map FFN
- A scaled INT8 row that stores float-expanded weights instead of int8 codes
- Recovery steps other than the pinned budget for that row
- Any NumPy and PyTorch accuracy gap above 1e-12
- CUDA selected when a CPU device was required
- One row throws. Finished rows are written and the process exits with an error

`pytest` covers the pinned row list and the published-accuracy gate, without a full Fashion-MNIST timing.

```bash
pip install -e ".[parity]"
python -m nef.transformer.int8_factored_runtime --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-int8-factored-runtime/` and, with `--publish`, `docs/report/transformer-int8-factored-runtime.md`. That note does not replace the NumPy INT8 factored report or the earlier dual-kernel notes.

## Out of this experiment

INT8 of a factored row that still misses the floor, INT8 of an unrecovered factored row, a new recovery budget, GPU timing, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-int8-factored-runtime.md`. NumPy accuracies matched the published INT8 factored table. Both INT8 paths of every factored net cleared 0.8657. The two runtimes chose different rows. NumPy chose **ffn low-rank 0.25 of ffn prune 30% + recover + recover 800**, accuracy 0.8683, at 3779.6 examples per second. PyTorch chose **int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800**, accuracy 0.8678, at 11664.2. Those two rows are 0.2 examples per second apart on NumPy and 0.6 apart on PyTorch. Both stayed faster than the same-run float reference `ffn prune 30% + recover` on both kernels. The NumPy-only note chose that dequant INT8 row; this re-time does not keep that choice on NumPy. The published transformer table is unchanged. Decisions in this file were not changed after those scores.
