# Transformer longer-recovery PyTorch runtime, specification

This file is pinned before the run. The 800-step recovery note timed six rows in NumPy only. On that run, `head prune 1 + ffn prune 30% + recover 800` scored 0.8678 at 3864.4 examples per second and was the fastest row at or above the 0.8657 floor. The 400-step dual-kernel note still chooses `ffn prune 30% + recover`. This experiment times the same six rows under NumPy and PyTorch in one process, so that 800-step ranking is not a NumPy-only result.

PyTorch is still not the system under study for the math. Weights come from the NumPy checkpoint and the same recovery function as `docs/specs/transformer-longer-recovery.md`.

## Pinned inputs

| Item | Value |
| --- | --- |
| Checkpoint | `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, seed 0 |
| Data | Official Fashion-MNIST |
| Rows | The six names in `docs/specs/transformer-longer-recovery.md`: baseline, `ffn prune 30% + recover`, `head prune 1 + recover`, `head prune 1 + recover 800`, `head prune 1 + ffn prune 30% + recover`, `head prune 1 + ffn prune 30% + recover 800` |
| Recovery | Adam, learning rate 0.001, batch 128, seed 0. Reference budget 400 steps. Longer budget 800 steps |
| Baseline test accuracy | NumPy float64 re-score. Must lie within 0.0001 of 0.8744 or the command exits |
| Published NumPy accuracies | Each row's NumPy accuracy must lie within 0.0001 of the longer-recovery report: 0.8744, 0.8688, 0.8626, 0.8714, 0.8626, 0.8678 |
| Quality floor | 0.99 of the re-scored baseline accuracy, reported as 0.8657 |
| Timing | Batch 64, 20 discarded warmups, 100 timed iterations. NumPy first, then PyTorch, serially per row |
| Threads | One BLAS thread for NumPy when the runtime allows it. `torch.set_num_threads(1)` for the PyTorch timed loop |
| Device | CPU only. CUDA stays unused |
| Dtype | float64 |

## What each runtime times

NumPy uses the same float64 predict path as the longer-recovery note. PyTorch builds a float64 forward from the same recovered parameters. Head count and FFN width come from those parameters. Accuracy on NumPy and PyTorch must agree within absolute 1e-12 for every row. A larger gap fails the run.

## Choice under the floor

Each runtime picks the highest throughput among these six rows whose test accuracy is at least the floor. The floor is not lowered. If the two choices differ, that difference is the result. `docs/report/transformer-longer-recovery.md` and `docs/report/transformer-pytorch-runtime.md` are not rewritten.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- A NumPy accuracy outside 0.0001 of the published longer-recovery accuracy for that row
- A missing row, or a row whose name order differs from the pinned list
- A head-prune row whose head count is not 3
- A combined row whose FFN hidden width is not the width of `ffn prune 30%`
- A combined row whose QKV still has 192 output units
- Residual width other than 64
- Any NumPy and PyTorch accuracy gap above 1e-12
- CUDA selected when a CPU device was required
- One row throws. Finished rows are written and the process exits with an error

`pytest` covers the pinned row list and the published-accuracy gate, without a full Fashion-MNIST timing.

```bash
pip install -e ".[parity]"
python -m nef.transformer.longer_recovery_runtime --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-longer-recovery-runtime/` and, with `--publish`, `docs/report/transformer-longer-recovery-runtime.md`. That note does not replace the NumPy longer-recovery report or the 400-step dual-kernel note.

## Out of this experiment

A new recovery budget, the rest of the 400-step grid, GPU timing, INT8 or low-rank of an 800-step net, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-longer-recovery-runtime.md`. Both runtimes chose **head prune 1 + ffn prune 30% + recover 800**, accuracy 0.8678. NumPy measured 3823.1 examples per second. PyTorch measured 12874.7. Decisions in this file were not changed after those scores.
