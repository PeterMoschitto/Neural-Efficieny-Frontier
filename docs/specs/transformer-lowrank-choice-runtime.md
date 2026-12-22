# Transformer low-rank of the floor choice PyTorch runtime, specification

This file is pinned before the run. The low-rank-of-choice note timed four rows in NumPy only. On that run, `ffn prune 30% + recover` repeated 0.8688. Low-rank 0.5 scored 0.8614 and missed the 0.8657 floor. Low-rank 0.25 scored 0.8137 and missed. Both factored rows were faster than the same-run float choice at 3164.8/s (3729.3 and 3659.2). That run chose `ffn prune 30% + recover`. This experiment times the same four rows under NumPy and PyTorch in one process, so that miss and that ranking are not NumPy-only results.

PyTorch is still not the system under study for the math. Weights come from the NumPy checkpoint and the same conversions and recovery budget as `docs/specs/transformer-lowrank-choice.md`. No recovery runs after factoring.

## Pinned inputs

| Item | Value |
| --- | --- |
| Checkpoint | `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, seed 0 |
| Data | Official Fashion-MNIST |
| Rows | The four names in `docs/specs/transformer-lowrank-choice.md`, in that order |
| Recovery | Adam, learning rate 0.001, batch 128, seed 0, 400 steps before factoring |
| Baseline test accuracy | NumPy float64 re-score. Must lie within 0.0001 of 0.8744 or the command exits |
| Published NumPy accuracies | Each row's NumPy accuracy must lie within 0.0001 of the low-rank-of-choice report: 0.8744, 0.8688, 0.8614, 0.8137 |
| Quality floor | 0.99 of the re-scored baseline accuracy, reported as 0.8657 |
| Timing | Batch 64, 20 discarded warmups, 100 timed iterations. NumPy first, then PyTorch, serially per row |
| Threads | One BLAS thread for NumPy when the runtime allows it. `torch.set_num_threads(1)` for the PyTorch timed loop |
| Device | CPU only. CUDA stays unused |
| Dtype | float64 |

## What each runtime times

NumPy uses the same predict paths as the low-rank-of-choice note. PyTorch builds a float64 forward from the same converted parameters, including the identity activations between paired FFN factors. Accuracy on NumPy and PyTorch must agree within absolute 1e-12 for every row. A larger gap fails the run.

## Choice under the floor

Each runtime picks the highest throughput among these four rows whose test accuracy is at least the floor. The floor is not lowered. If the two choices differ, that difference is the result. `docs/report/transformer-lowrank-choice.md`, `docs/report/transformer.md`, and the earlier dual-kernel notes are not rewritten.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- A NumPy accuracy outside 0.0001 of the published low-rank-of-choice accuracy for that row
- A missing row, or a row whose name order differs from the pinned list
- A recovered float row whose FFN expand width is not 90, FLOPs are not 2147072, or float bytes are not 498160
- A low-rank row whose FFN is still two dense maps, or whose GELU sits between paired factors
- A low-rank 0.5 row whose FLOPs are not 2033920 or whose stored bytes are not 472560
- A low-rank 0.25 row whose FLOPs are not 1698816 or whose stored bytes are not 393200
- Residual width other than 64
- Recovery steps other than 400
- Any NumPy and PyTorch accuracy gap above 1e-12
- CUDA selected when a CPU device was required
- One row throws. Finished rows are written and the process exits with an error

`pytest` covers the pinned row list and the published-accuracy gate, without a full Fashion-MNIST timing.

```bash
pip install -e ".[parity]"
python -m nef.transformer.lowrank_choice_runtime --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-lowrank-choice-runtime/` and, with `--publish`, `docs/report/transformer-lowrank-choice-runtime.md`. That note does not replace the NumPy low-rank-of-choice report or the earlier dual-kernel notes.

## Out of this experiment

Recovery after factoring, INT8 of any other recovered combination, a new recovery budget, GPU timing, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-lowrank-choice-runtime.md`. Both runtimes chose **ffn prune 30% + recover**, accuracy 0.8688. NumPy measured 3511.8 examples per second. PyTorch measured 10627.7. Both low-rank rows missed 0.8657 at 0.8614 and 0.8137. Neither factored row was faster than the float choice on both kernels; the NumPy-only note's low-rank speed win did not survive this re-time. Decisions in this file were not changed after those scores.
