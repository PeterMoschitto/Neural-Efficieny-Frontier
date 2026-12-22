# Transformer recovery after low-rank of the floor choice PyTorch runtime, specification

This file is pinned before the run. The post-factor recovery note timed six rows in NumPy only. On that run, `ffn prune 30% + recover` repeated 0.8688. Unrecovered factors repeated 0.8614 and 0.8137. After a second 400-step recovery, low-rank 0.5 scored 0.8630 and low-rank 0.25 scored 0.8639; both still missed the 0.8657 floor. That run chose `ffn prune 30% + recover`. This experiment times the same six rows under NumPy and PyTorch in one process, so that miss and that ranking are not NumPy-only results.

PyTorch is still not the system under study for the math. Weights come from the NumPy checkpoint and the same conversions and recovery budgets as `docs/specs/transformer-lowrank-choice-recovery.md`. The first recovery runs before factoring. The second recovery runs on the factored parameters.

## Pinned inputs

| Item | Value |
| --- | --- |
| Checkpoint | `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, seed 0 |
| Data | Official Fashion-MNIST |
| Rows | The six names in `docs/specs/transformer-lowrank-choice-recovery.md`, in that order |
| Recovery | Adam, learning rate 0.001, batch 128, seed 0, 400 steps before factoring, then 400 steps after factoring |
| Baseline test accuracy | NumPy float64 re-score. Must lie within 0.0001 of 0.8744 or the command exits |
| Published NumPy accuracies | Each row's NumPy accuracy must lie within 0.0001 of the post-factor recovery report: 0.8744, 0.8688, 0.8614, 0.8630, 0.8137, 0.8639 |
| Quality floor | 0.99 of the re-scored baseline accuracy, reported as 0.8657 |
| Timing | Batch 64, 20 discarded warmups, 100 timed iterations. NumPy first, then PyTorch, serially per row |
| Threads | One BLAS thread for NumPy when the runtime allows it. `torch.set_num_threads(1)` for the PyTorch timed loop |
| Device | CPU only. CUDA stays unused |
| Dtype | float64 |

## What each runtime times

NumPy uses the same predict paths as the post-factor recovery note. PyTorch builds a float64 forward from the same converted parameters, including the identity activations between paired FFN factors. Accuracy on NumPy and PyTorch must agree within absolute 1e-12 for every row. A larger gap fails the run.

## Choice under the floor

Each runtime picks the highest throughput among these six rows whose test accuracy is at least the floor. The floor is not lowered. If the two choices differ, that difference is the result. `docs/report/transformer-lowrank-choice-recovery.md`, `docs/report/transformer.md`, and the earlier dual-kernel notes are not rewritten.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- A NumPy accuracy outside 0.0001 of the published post-factor recovery accuracy for that row
- A missing row, or a row whose name order differs from the pinned list
- A recovered float row whose FFN expand width is not 90, FLOPs are not 2147072, or float bytes are not 498160
- A low-rank row whose FFN is still two dense maps, or whose GELU sits between paired factors
- A low-rank 0.5 row (recovered or not) whose FLOPs are not 2033920 or whose stored bytes are not 472560
- A low-rank 0.25 row (recovered or not) whose FLOPs are not 1698816 or whose stored bytes are not 393200
- Residual width other than 64
- Either recovery budget other than 400
- Any NumPy and PyTorch accuracy gap above 1e-12
- CUDA selected when a CPU device was required
- One row throws. Finished rows are written and the process exits with an error

`pytest` covers the pinned row list and the published-accuracy gate, without a full Fashion-MNIST timing.

```bash
pip install -e ".[parity]"
python -m nef.transformer.lowrank_choice_recovery_runtime --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-lowrank-choice-recovery-runtime/` and, with `--publish`, `docs/report/transformer-lowrank-choice-recovery-runtime.md`. That note does not replace the NumPy post-factor recovery report or the earlier dual-kernel notes.

## Out of this experiment

An 800-step second recovery, INT8 of any recovered combination, GPU timing, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-lowrank-choice-recovery-runtime.md`. Both runtimes chose **ffn prune 30% + recover**, accuracy 0.8688. NumPy measured 3789.6 examples per second. PyTorch measured 11434.0. Both recovered factor rows still missed 0.8657 at 0.8630 and 0.8639. The recovered 0.25 row was faster than the float choice on both kernels (3823.9 / 11526.2) and still missed. Decisions in this file were not changed after those scores.
