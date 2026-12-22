# Transformer longer recovery after low-rank of the floor choice PyTorch runtime, specification

This file is pinned before the run. The 800-step post-factor recovery note timed eight rows in NumPy only. On that run, both 800-step factored rows cleared the 0.8657 floor: low-rank 0.5 scored 0.8743 and stayed slower than the float choice, and low-rank 0.25 scored 0.8683 at 3747.7 examples per second, faster than `ffn prune 30% + recover` at 3727.2. That NumPy run chose `ffn low-rank 0.25 of ffn prune 30% + recover + recover 800`. The throughput gap was small. This experiment times the same eight rows under NumPy and PyTorch in one process, so that clear and that ranking are not NumPy-only results.

PyTorch is still not the system under study for the math. Weights come from the NumPy checkpoint and the same conversions and recovery budgets as `docs/specs/transformer-lowrank-choice-longer-recovery.md`. The first recovery runs before factoring. The 800-step recovery starts from the factored net. It does not continue from the 400-step post-factor recovered weights.

## Pinned inputs

| Item | Value |
| --- | --- |
| Checkpoint | `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, seed 0 |
| Data | Official Fashion-MNIST |
| Rows | The eight names in `docs/specs/transformer-lowrank-choice-longer-recovery.md`, in that order |
| Recovery | Adam, learning rate 0.001, batch 128, seed 0, 400 steps before factoring, then 400 or 800 steps after factoring |
| Baseline test accuracy | NumPy float64 re-score. Must lie within 0.0001 of 0.8744 or the command exits |
| Published NumPy accuracies | Each row's NumPy accuracy must lie within 0.0001 of the longer post-factor recovery report: 0.8744, 0.8688, 0.8614, 0.8630, 0.8743, 0.8137, 0.8639, 0.8683 |
| Quality floor | 0.99 of the re-scored baseline accuracy, reported as 0.8657 |
| Timing | Batch 64, 20 discarded warmups, 100 timed iterations. NumPy first, then PyTorch, serially per row |
| Threads | One BLAS thread for NumPy when the runtime allows it. `torch.set_num_threads(1)` for the PyTorch timed loop |
| Device | CPU only. CUDA stays unused |
| Dtype | float64 |

## What each runtime times

NumPy uses the same predict paths as the longer post-factor recovery note. PyTorch builds a float64 forward from the same converted parameters, including the identity activations between paired FFN factors. Accuracy on NumPy and PyTorch must agree within absolute 1e-12 for every row. A larger gap fails the run.

## Choice under the floor

Each runtime picks the highest throughput among these eight rows whose test accuracy is at least the floor. The floor is not lowered. If the two choices differ, that difference is the result. `docs/report/transformer-lowrank-choice-longer-recovery.md`, `docs/report/transformer.md`, and the earlier dual-kernel notes are not rewritten.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- A NumPy accuracy outside 0.0001 of the published longer post-factor recovery accuracy for that row
- A missing row, or a row whose name order differs from the pinned list
- A recovered float row whose FFN expand width is not 90, FLOPs are not 2147072, or float bytes are not 498160
- A low-rank row whose FFN is still two dense maps, or whose GELU sits between paired factors
- A low-rank 0.5 row (recovered or not, either budget) whose FLOPs are not 2033920 or whose stored bytes are not 472560
- A low-rank 0.25 row (recovered or not, either budget) whose FLOPs are not 1698816 or whose stored bytes are not 393200
- Residual width other than 64
- The first recovery budget other than 400, the reference post-factor budget other than 400, or the longer post-factor budget other than 800
- Any NumPy and PyTorch accuracy gap above 1e-12
- CUDA selected when a CPU device was required
- One row throws. Finished rows are written and the process exits with an error

`pytest` covers the pinned row list and the published-accuracy gate, without a full Fashion-MNIST timing.

```bash
pip install -e ".[parity]"
python -m nef.transformer.lowrank_choice_longer_recovery_runtime --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-lowrank-choice-longer-recovery-runtime/` and, with `--publish`, `docs/report/transformer-lowrank-choice-longer-recovery-runtime.md`. That note does not replace the NumPy longer post-factor recovery report or the earlier dual-kernel notes.

## Out of this experiment

INT8 of any recovered combination, GPU timing, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-lowrank-choice-longer-recovery-runtime.md`. Both 800-step factored rows still clear 0.8657 at 0.8743 and 0.8683. Both stay slower than `ffn prune 30% + recover` on both kernels. Both runtimes chose **ffn prune 30% + recover**, accuracy 0.8688. NumPy measured 3751.2 examples per second. PyTorch measured 11153.8. The NumPy-only speed win of the 800-step 0.25 row did not survive this re-time. Decisions in this file were not changed after those scores.
