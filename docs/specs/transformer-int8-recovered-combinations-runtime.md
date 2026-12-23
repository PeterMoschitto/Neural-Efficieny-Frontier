# Transformer INT8 of recovered head and FFN combinations PyTorch runtime, specification

This file is pinned before the run. The INT8 recovered-combination note timed 17 rows in NumPy only. On that run every quantized combination cleared the 0.8657 floor. The run chose `int8 of head prune 1 + ffn prune 30% + recover 800` at 0.8685 and 3831.0 examples per second, faster than the same-run float reference `ffn prune 30% + recover` at 3767.9. Scaled INT8 of that net stored 78496 bytes and measured 3735.0. This experiment times the same 17 rows under NumPy and PyTorch in one process, so that clear and that ranking are not NumPy-only results.

PyTorch is still not the system under study for the math. Weights come from the NumPy checkpoint and the same conversions, recovery budgets, and quantization as `docs/specs/transformer-int8-recovered-combinations.md`. No recovery runs after quantization.

## Pinned inputs

| Item | Value |
| --- | --- |
| Checkpoint | `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, seed 0 |
| Data | Official Fashion-MNIST |
| Rows | The 17 names in `docs/specs/transformer-int8-recovered-combinations.md`, in that order |
| Recovery | Adam, learning rate 0.001, batch 128, seed 0. 400 steps, or 800 where that longer budget is the published recovered row |
| Baseline test accuracy | NumPy float64 re-score. Must lie within 0.0001 of 0.8744 or the command exits |
| Published NumPy accuracies | Each row's NumPy accuracy must lie within 0.0001 of the INT8 recovered-combination report |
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
| head prune 1 + ffn prune 30% + recover 800 | 0.8678 |
| int8 of head prune 1 + ffn prune 30% + recover 800 | 0.8685 |
| int8 scaled of head prune 1 + ffn prune 30% + recover 800 | 0.8685 |
| block 0 head prune 1 + block 1 ffn prune 30% + recover | 0.8663 |
| int8 of block 0 head prune 1 + block 1 ffn prune 30% + recover | 0.8668 |
| int8 scaled of block 0 head prune 1 + block 1 ffn prune 30% + recover | 0.8668 |
| block 1 head prune 1 + block 1 ffn prune 30% + recover | 0.8692 |
| int8 of block 1 head prune 1 + block 1 ffn prune 30% + recover | 0.8690 |
| int8 scaled of block 1 head prune 1 + block 1 ffn prune 30% + recover | 0.8690 |
| block 0 head prune 1 + block 0 ffn prune 30% + recover 800 | 0.8731 |
| int8 of block 0 head prune 1 + block 0 ffn prune 30% + recover 800 | 0.8725 |
| int8 scaled of block 0 head prune 1 + block 0 ffn prune 30% + recover 800 | 0.8725 |
| block 1 head prune 1 + block 0 ffn prune 30% + recover 800 | 0.8738 |
| int8 of block 1 head prune 1 + block 0 ffn prune 30% + recover 800 | 0.8742 |
| int8 scaled of block 1 head prune 1 + block 0 ffn prune 30% + recover 800 | 0.8742 |

## What each runtime times

NumPy uses the same predict paths as the INT8 recovered-combination note. PyTorch builds a float64 forward from the same converted parameters. The dequant path copies the dequantized float weights into that forward. The scaled path multiplies by the int8 codes and applies the float scale after the product, matching `predict_scaled`. Accuracy on NumPy and PyTorch must agree within absolute 1e-12 for every row. A larger gap fails the run.

## Choice under the floor

Each runtime picks the highest throughput among these 17 rows whose test accuracy is at least the floor. The floor is not lowered. If the two choices differ, that difference is the result. `docs/report/transformer-int8-recovered-combinations.md`, `docs/report/transformer.md`, and the earlier dual-kernel notes are not rewritten.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- A NumPy accuracy outside 0.0001 of the published INT8 recovered-combination accuracy for that row
- A missing row, or a row whose name order differs from the pinned list
- A both-blocks combination whose head count is not 3 in both blocks, or whose FFN width is not 90
- A one-block combination whose pruned block is not 3 heads, or whose other block is not 4 heads
- Residual width other than 64
- FLOPs other than the pinned count on a recovered or INT8 row
- Float stored bytes other than the pinned count on a float recovered row or a dequant INT8 row
- A scaled INT8 row that stores float-expanded weights instead of int8 codes
- Recovery steps other than 400 or 800, as pinned for that row
- Any NumPy and PyTorch accuracy gap above 1e-12
- CUDA selected when a CPU device was required
- One row throws. Finished rows are written and the process exits with an error

`pytest` covers the pinned row list and the published-accuracy gate, without a full Fashion-MNIST timing.

```bash
pip install -e ".[parity]"
python -m nef.transformer.int8_recovered_combinations_runtime --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-int8-recovered-combinations-runtime/` and, with `--publish`, `docs/report/transformer-int8-recovered-combinations-runtime.md`. That note does not replace the NumPy INT8 recovered-combination report or the earlier dual-kernel notes.

## Out of this experiment

INT8 of a factored net, INT8 of a single-site recovered row, a new recovery budget, GPU timing, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-int8-recovered-combinations-runtime.md`. NumPy accuracies matched the published INT8 recovered-combination table. Both runtimes chose **int8 of head prune 1 + ffn prune 30% + recover 800**, accuracy 0.8685. NumPy measured 3855.6 examples per second. PyTorch measured 12867.9. That row stayed faster than the same-run float reference `ffn prune 30% + recover` on both kernels. Scaled INT8 of that net stored 78496 bytes. NumPy measured 3707.1, slower than the float reference. PyTorch measured 11747.5, faster than the float reference. The other quantized combinations cleared 0.8657 and stayed slower than the float reference on both kernels. The published transformer table is unchanged. Decisions in this file were not changed after those scores.
