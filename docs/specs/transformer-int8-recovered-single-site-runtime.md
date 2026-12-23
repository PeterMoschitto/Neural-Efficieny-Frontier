# Transformer INT8 of recovered single-site rows PyTorch runtime, specification

This file is pinned before the run. The INT8 recovered single-site note timed 29 rows in NumPy only. On that run both INT8 paths of every recovered net cleared the 0.8657 floor. The run chose `ffn prune 30% + recover` at 0.8688 and 3756.4 examples per second. Every quantized row stayed slower than that float reference. The fastest quantized row was `int8 of block 0 ffn prune 30% + recover` at 0.8689 and 3308.4. This experiment times the same 29 rows under NumPy and PyTorch in one process, so that clear and that ranking are not NumPy-only results.

PyTorch is still not the system under study for the math. Weights come from the NumPy checkpoint and the same conversions, recovery budgets, and quantization as `docs/specs/transformer-int8-recovered-single-site.md`. No recovery runs after quantization.

## Pinned inputs

| Item | Value |
| --- | --- |
| Checkpoint | `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, seed 0 |
| Data | Official Fashion-MNIST |
| Rows | The 29 names in `docs/specs/transformer-int8-recovered-single-site.md`, in that order |
| Recovery | Adam, learning rate 0.001, batch 128, seed 0. 400 steps, or 800 where that longer budget is the published recovered row |
| Baseline test accuracy | NumPy float64 re-score. Must lie within 0.0001 of 0.8744 or the command exits |
| Published NumPy accuracies | Each row's NumPy accuracy must lie within 0.0001 of the INT8 recovered single-site report |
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
| block 0 ffn prune 10% + recover | 0.8728 |
| int8 of block 0 ffn prune 10% + recover | 0.8728 |
| int8 scaled of block 0 ffn prune 10% + recover | 0.8728 |
| block 0 ffn prune 20% + recover | 0.8727 |
| int8 of block 0 ffn prune 20% + recover | 0.8727 |
| int8 scaled of block 0 ffn prune 20% + recover | 0.8727 |
| block 0 ffn prune 30% + recover | 0.8691 |
| int8 of block 0 ffn prune 30% + recover | 0.8689 |
| int8 scaled of block 0 ffn prune 30% + recover | 0.8689 |
| block 1 ffn prune 10% + recover | 0.8721 |
| int8 of block 1 ffn prune 10% + recover | 0.8715 |
| int8 scaled of block 1 ffn prune 10% + recover | 0.8715 |
| block 1 ffn prune 20% + recover | 0.8742 |
| int8 of block 1 ffn prune 20% + recover | 0.8739 |
| int8 scaled of block 1 ffn prune 20% + recover | 0.8739 |
| block 1 ffn prune 30% + recover | 0.8722 |
| int8 of block 1 ffn prune 30% + recover | 0.8720 |
| int8 scaled of block 1 ffn prune 30% + recover | 0.8720 |
| block 1 head prune 1 + recover | 0.8678 |
| int8 of block 1 head prune 1 + recover | 0.8681 |
| int8 scaled of block 1 head prune 1 + recover | 0.8681 |
| block 0 head prune 1 + recover 800 | 0.8716 |
| int8 of block 0 head prune 1 + recover 800 | 0.8719 |
| int8 scaled of block 0 head prune 1 + recover 800 | 0.8719 |
| head prune 1 + recover 800 | 0.8714 |
| int8 of head prune 1 + recover 800 | 0.8708 |
| int8 scaled of head prune 1 + recover 800 | 0.8708 |

## What each runtime times

NumPy uses the same predict paths as the INT8 recovered single-site note. PyTorch builds a float64 forward from the same converted parameters. The dequant path copies the dequantized float weights into that forward. The scaled path multiplies by the int8 codes and applies the float scale after the product, matching `predict_scaled`. Accuracy on NumPy and PyTorch must agree within absolute 1e-12 for every row. A larger gap fails the run.

## Choice under the floor

Each runtime picks the highest throughput among these 29 rows whose test accuracy is at least the floor. The floor is not lowered. If the two choices differ, that difference is the result. `docs/report/transformer-int8-recovered-single-site.md`, `docs/report/transformer.md`, and the earlier dual-kernel notes are not rewritten.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- A NumPy accuracy outside 0.0001 of the published INT8 recovered single-site accuracy for that row
- A missing row, or a row whose name order differs from the pinned list
- A one-block FFN prune whose pruned width is not the pinned width, or whose other FFN width is not 128
- A one-block head drop whose pruned block is not 3 heads, or whose other block is not 4 heads
- `head prune 1 + recover 800` whose head count is not 3 in both blocks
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
python -m nef.transformer.int8_recovered_single_site_runtime --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-int8-recovered-single-site-runtime/` and, with `--publish`, `docs/report/transformer-int8-recovered-single-site-runtime.md`. That note does not replace the NumPy INT8 recovered single-site report or the earlier dual-kernel notes.

## Out of this experiment

INT8 of a factored net, INT8 of an unrecovered one-site row, a new recovery budget, GPU timing, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-int8-recovered-single-site-runtime.md`. NumPy accuracies matched the published INT8 recovered single-site table. Both runtimes chose **ffn prune 30% + recover**, accuracy 0.8688. NumPy measured 3754.2 examples per second. PyTorch measured 11262.3. Every quantized row cleared 0.8657 and stayed slower than that float reference on both kernels. The fastest quantized NumPy row was `int8 of block 0 ffn prune 30% + recover` at 0.8689 and 3270.6. The fastest quantized PyTorch row was `int8 of head prune 1 + recover 800` at 0.8708 and 10557.8. The published transformer table is unchanged. Decisions in this file were not changed after those scores.
