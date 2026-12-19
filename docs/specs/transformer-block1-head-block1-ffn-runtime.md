# Transformer block-1 head plus block-1 FFN prune PyTorch runtime, specification

This file is pinned before the run. The same-block note timed six rows in NumPy only. On that run, `block 1 head prune 1 + block 1 ffn prune 30% + recover` scored 0.8692 and cleared the 0.8657 floor. It measured 3288.3 examples per second, slower than `ffn prune 30% + recover` at 3761.6. That run chose `ffn prune 30% + recover`. The recovered combination cleared the floor by 0.0035. This experiment times the same six rows under NumPy and PyTorch in one process, so that ranking is not a NumPy-only result.

PyTorch is still not the system under study for the math. Weights come from the NumPy checkpoint and the same conversions and recovery budget as `docs/specs/transformer-block1-head-block1-ffn.md`.

## Pinned inputs

| Item | Value |
| --- | --- |
| Checkpoint | `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, seed 0 |
| Data | Official Fashion-MNIST |
| Rows | The six names in `docs/specs/transformer-block1-head-block1-ffn.md`, in that order |
| Recovery | Adam, learning rate 0.001, batch 128, seed 0, 400 steps |
| Baseline test accuracy | NumPy float64 re-score. Must lie within 0.0001 of 0.8744 or the command exits |
| Published NumPy accuracies | Each row's NumPy accuracy must lie within 0.0001 of the same-block report: 0.8744, 0.8688, 0.8744, 0.8678, 0.8542, 0.8692 |
| Quality floor | 0.99 of the re-scored baseline accuracy, reported as 0.8657 |
| Timing | Batch 64, 20 discarded warmups, 100 timed iterations. NumPy first, then PyTorch, serially per row |
| Threads | One BLAS thread for NumPy when the runtime allows it. `torch.set_num_threads(1)` for the PyTorch timed loop |
| Device | CPU only. CUDA stays unused |
| Dtype | float64 |

## What each runtime times

NumPy uses the same float64 predict path as the same-block note. PyTorch builds a float64 forward from the same parameters. Head count and FFN width come from those parameters. On a combined row, block 0 keeps 4 heads and FFN width 128, and block 1 keeps 3 heads and FFN width 90. Accuracy on NumPy and PyTorch must agree within absolute 1e-12 for every row. A larger gap fails the run.

## Choice under the floor

Each runtime picks the highest throughput among these six rows whose test accuracy is at least the floor. The floor is not lowered. If the two choices differ, that difference is the result. `docs/report/transformer-block1-head-block1-ffn.md`, `docs/report/transformer.md`, and the earlier dual-kernel notes are not rewritten.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- A NumPy accuracy outside 0.0001 of the published same-block accuracy for that row
- A missing row, or a row whose name order differs from the pinned list
- A combined row whose block 0 is not 4 heads, or whose block 1 is not 3 heads
- A combined row whose block 1 QKV still has 192 output units
- A combined row whose block 0 FFN width is not 128, or whose block 1 FFN width is not 90
- A combined row whose FLOPs or stored bytes differ from 2154688 and 504224
- Residual width other than 64
- Recovery budget other than 400
- Any NumPy and PyTorch accuracy gap above 1e-12
- CUDA selected when a CPU device was required
- One row throws. Finished rows are written and the process exits with an error

`pytest` covers the pinned row list and the published-accuracy gate, without a full Fashion-MNIST timing.

```bash
pip install -e ".[parity]"
python -m nef.transformer.block1_head_block1_ffn_runtime --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-block1-head-block1-ffn-runtime/` and, with `--publish`, `docs/report/transformer-block1-head-block1-ffn-runtime.md`. That note does not replace the NumPy same-block report or the earlier dual-kernel notes.

## Out of this experiment

An 800-step recovery, the other mixed sites, both-blocks head prune, the rest of the conversion grid, GPU timing, INT8 or low-rank of the combined net, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-block1-head-block1-ffn-runtime.md`. Both runtimes chose **ffn prune 30% + recover**, accuracy 0.8688. NumPy measured 3739.9 examples per second. PyTorch measured 10991.7. `block 1 head prune 1 + block 1 ffn prune 30% + recover` scored 0.8692 and cleared 0.8657, and it stayed slower than that choice on both kernels. Decisions in this file were not changed after those scores.
