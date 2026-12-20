# Transformer combination longer recovery PyTorch runtime, specification

This file is pinned before the run. The combination longer-recovery note timed six rows in NumPy only. On that run, `block 0 head prune 1 + block 0 ffn prune 30% + recover 800` scored 0.8731 and cleared the 0.8657 floor at 3248.1 examples per second. `block 1 head prune 1 + block 0 ffn prune 30% + recover 800` scored 0.8738 and cleared the floor at 3319.9. That run chose `ffn prune 30% + recover` at 3751.1. Both 800-step rows stayed slower than that choice. This experiment times the same six rows under NumPy and PyTorch in one process, so that clear and that ranking are not NumPy-only results.

PyTorch is still not the system under study for the math. Weights come from the NumPy checkpoint and the same conversions and recovery budgets as `docs/specs/transformer-combination-longer-recovery.md`. The 800-step recovery starts from the converted net. It does not continue from the 400-step recovered weights.

## Pinned inputs

| Item | Value |
| --- | --- |
| Checkpoint | `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, seed 0 |
| Data | Official Fashion-MNIST |
| Rows | The six names in `docs/specs/transformer-combination-longer-recovery.md`, in that order |
| Recovery | Adam, learning rate 0.001, batch 128, seed 0. Reference budget 400 steps. Longer budget 800 steps |
| Baseline test accuracy | NumPy float64 re-score. Must lie within 0.0001 of 0.8744 or the command exits |
| Published NumPy accuracies | Each row's NumPy accuracy must lie within 0.0001 of the combination longer-recovery report: 0.8744, 0.8688, 0.8648, 0.8731, 0.8642, 0.8738 |
| Quality floor | 0.99 of the re-scored baseline accuracy, reported as 0.8657 |
| Timing | Batch 64, 20 discarded warmups, 100 timed iterations. NumPy first, then PyTorch, serially per row |
| Threads | One BLAS thread for NumPy when the runtime allows it. `torch.set_num_threads(1)` for the PyTorch timed loop |
| Device | CPU only. CUDA stays unused |
| Dtype | float64 |

## What each runtime times

NumPy uses the same float64 predict path as the combination longer-recovery note. PyTorch builds a float64 forward from the same recovered parameters. Head count and FFN width come from those parameters. On a block-0 same-block row, block 0 keeps 3 heads and FFN width 90, and block 1 keeps 4 heads and FFN width 128. On a mixed-site row, block 0 keeps 4 heads and FFN width 90, and block 1 keeps 3 heads and FFN width 128. Accuracy on NumPy and PyTorch must agree within absolute 1e-12 for every row. A larger gap fails the run.

## Choice under the floor

Each runtime picks the highest throughput among these six rows whose test accuracy is at least the floor. The floor is not lowered. If the two choices differ, that difference is the result. `docs/report/transformer-combination-longer-recovery.md`, `docs/report/transformer.md`, and the earlier dual-kernel notes are not rewritten.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- A NumPy accuracy outside 0.0001 of the published combination longer-recovery accuracy for that row
- A missing row, or a row whose name order differs from the pinned list
- A block-0 same-block row whose block 0 is not 3 heads, or whose block 1 is not 4 heads
- A block-0 same-block row whose block 0 QKV still has 192 output units
- A mixed-site row whose block 0 is not 4 heads, or whose block 1 is not 3 heads
- A mixed-site row whose block 1 QKV still has 192 output units
- A combination row whose block 0 FFN width is not 90, or whose block 1 FFN width is not 128
- Residual width other than 64
- FLOPs or stored bytes on a combination row that differ from 2154688 and 504224
- The longer budget is not 800, or the reference budget is not 400
- Any NumPy and PyTorch accuracy gap above 1e-12
- CUDA selected when a CPU device was required
- One row throws. Finished rows are written and the process exits with an error

`pytest` covers the pinned row list and the published-accuracy gate, without a full Fashion-MNIST timing.

```bash
pip install -e ".[parity]"
python -m nef.transformer.combination_longer_recovery_runtime --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-combination-longer-recovery-runtime/` and, with `--publish`, `docs/report/transformer-combination-longer-recovery-runtime.md`. That note does not replace the NumPy combination longer-recovery report or the earlier dual-kernel notes.

## Out of this experiment

A new recovery budget, longer recovery of a combination that already cleared the floor after 400 steps, both-blocks head prune, the rest of the conversion grid, GPU timing, INT8 or low-rank of a recovered net, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-combination-longer-recovery-runtime.md`. Both runtimes chose **ffn prune 30% + recover**, accuracy 0.8688. NumPy measured 3741.2 examples per second. PyTorch measured 11038.5. `block 0 head prune 1 + block 0 ffn prune 30% + recover 800` scored 0.8731 and cleared 0.8657, and it stayed slower than that choice on both kernels. `block 1 head prune 1 + block 0 ffn prune 30% + recover 800` scored 0.8738 and cleared 0.8657, and it stayed slower than that choice on both kernels. Decisions in this file were not changed after those scores.
