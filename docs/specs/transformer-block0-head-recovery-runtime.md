# Transformer block-0 head recovery PyTorch runtime, specification

This file is pinned before the run. The block-0 head recovery note timed four rows in NumPy only. On that run, `block 0 head prune 1 + recover 800` scored 0.8716 and cleared the 0.8657 floor. It measured 2877.7 examples per second, slower than `ffn prune 30% + recover` at 3773.2. That run chose `ffn prune 30% + recover`. This experiment times the same four rows under NumPy and PyTorch in one process, so that ranking is not a NumPy-only result.

PyTorch is still not the system under study for the math. Weights come from the NumPy checkpoint and the same conversions and recovery budgets as `docs/specs/transformer-block0-head-recovery.md`.

## Pinned inputs

| Item | Value |
| --- | --- |
| Checkpoint | `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, seed 0 |
| Data | Official Fashion-MNIST |
| Rows | The four names in `docs/specs/transformer-block0-head-recovery.md`: baseline, `ffn prune 30% + recover`, `block 0 head prune 1 + recover`, `block 0 head prune 1 + recover 800` |
| Recovery | Adam, learning rate 0.001, batch 128, seed 0. Reference budget 400 steps. Longer budget 800 steps |
| Baseline test accuracy | NumPy float64 re-score. Must lie within 0.0001 of 0.8744 or the command exits |
| Published NumPy accuracies | Each row's NumPy accuracy must lie within 0.0001 of the block-0 head recovery report: 0.8744, 0.8688, 0.8644, 0.8716 |
| Quality floor | 0.99 of the re-scored baseline accuracy, reported as 0.8657 |
| Timing | Batch 64, 20 discarded warmups, 100 timed iterations. NumPy first, then PyTorch, serially per row |
| Threads | One BLAS thread for NumPy when the runtime allows it. `torch.set_num_threads(1)` for the PyTorch timed loop |
| Device | CPU only. CUDA stays unused |
| Dtype | float64 |

## What each runtime times

NumPy uses the same float64 predict path as the block-0 head recovery note. PyTorch builds a float64 forward from the same recovered parameters. Head count and FFN width come from those parameters, including block 0 at 3 heads next to block 1 at 4 heads. Accuracy on NumPy and PyTorch must agree within absolute 1e-12 for every row. A larger gap fails the run.

## Choice under the floor

Each runtime picks the highest throughput among these four rows whose test accuracy is at least the floor. The floor is not lowered. If the two choices differ, that difference is the result. `docs/report/transformer-block0-head-recovery.md`, `docs/report/transformer.md`, and the earlier dual-kernel notes are not rewritten.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- A NumPy accuracy outside 0.0001 of the published block-0 head recovery accuracy for that row
- A missing row, or a row whose name order differs from the pinned list
- A block-0 head-prune row whose block 0 is not 3 heads, or whose block 1 is not 4 heads
- A block-0 head-prune row whose block 0 QKV still has 192 output units
- An FFN width other than 128
- Residual width other than 64
- FLOPs or stored bytes on a block-0 head-prune row that differ from 2320064 and 543440
- The longer budget is not 800, or the reference budget is not 400
- Any NumPy and PyTorch accuracy gap above 1e-12
- CUDA selected when a CPU device was required
- One row throws. Finished rows are written and the process exits with an error

`pytest` covers the pinned row list and the published-accuracy gate, without a full Fashion-MNIST timing.

```bash
pip install -e ".[parity]"
python -m nef.transformer.block0_head_recovery_runtime --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-block0-head-recovery-runtime/` and, with `--publish`, `docs/report/transformer-block0-head-recovery-runtime.md`. That note does not replace the NumPy block-0 head recovery report or the earlier dual-kernel notes.

## Out of this experiment

A new recovery budget, longer recovery of any other site, both-blocks head prune, the rest of the conversion grid, GPU timing, INT8 or low-rank of the recovered net, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-block0-head-recovery-runtime.md`. Both runtimes chose **ffn prune 30% + recover**, accuracy 0.8688. NumPy measured 3760.5 examples per second. PyTorch measured 11090.1. `block 0 head prune 1 + recover 800` scored 0.8716 and cleared 0.8657, and it stayed slower than that choice on both kernels. Decisions in this file were not changed after those scores.
