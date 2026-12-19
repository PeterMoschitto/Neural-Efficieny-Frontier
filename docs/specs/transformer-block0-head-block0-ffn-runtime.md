# Transformer block-0 head plus block-0 FFN prune PyTorch runtime, specification

This file is pinned before the run. The block-0 same-block note timed six rows in NumPy only. On that run, `block 0 head prune 1 + block 0 ffn prune 30%` scored 0.8079. After 400 recovery steps the combination scored 0.8648 and still missed the 0.8657 floor, at 3318.5 examples per second. That run chose `ffn prune 30% + recover` at 3740.3. The recovered combination missed the floor by 0.0009. This experiment times the same six rows under NumPy and PyTorch in one process, so that miss and that ranking are not NumPy-only results.

PyTorch is still not the system under study for the math. Weights come from the NumPy checkpoint and the same conversions and recovery budget as `docs/specs/transformer-block0-head-block0-ffn.md`. Recovery stays at 400 steps. It is not raised to 800 in this experiment if the recovered row misses the floor.

## Pinned inputs

| Item | Value |
| --- | --- |
| Checkpoint | `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, seed 0 |
| Data | Official Fashion-MNIST |
| Rows | The six names in `docs/specs/transformer-block0-head-block0-ffn.md`, in that order |
| Recovery | Adam, learning rate 0.001, batch 128, seed 0, 400 steps |
| Baseline test accuracy | NumPy float64 re-score. Must lie within 0.0001 of 0.8744 or the command exits |
| Published NumPy accuracies | Each row's NumPy accuracy must lie within 0.0001 of the block-0 same-block report: 0.8744, 0.8688, 0.8529, 0.8644, 0.8079, 0.8648 |
| Quality floor | 0.99 of the re-scored baseline accuracy, reported as 0.8657 |
| Timing | Batch 64, 20 discarded warmups, 100 timed iterations. NumPy first, then PyTorch, serially per row |
| Threads | One BLAS thread for NumPy when the runtime allows it. `torch.set_num_threads(1)` for the PyTorch timed loop |
| Device | CPU only. CUDA stays unused |
| Dtype | float64 |

## What each runtime times

NumPy uses the same float64 predict path as the block-0 same-block note. PyTorch builds a float64 forward from the same parameters. Head count and FFN width come from those parameters. On a combined row, block 0 keeps 3 heads and FFN width 90, and block 1 keeps 4 heads and FFN width 128. Accuracy on NumPy and PyTorch must agree within absolute 1e-12 for every row. A larger gap fails the run.

## Choice under the floor

Each runtime picks the highest throughput among these six rows whose test accuracy is at least the floor. The floor is not lowered. If the two choices differ, that difference is the result. `docs/report/transformer-block0-head-block0-ffn.md`, `docs/report/transformer.md`, and the earlier dual-kernel notes are not rewritten.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- A NumPy accuracy outside 0.0001 of the published block-0 same-block accuracy for that row
- A missing row, or a row whose name order differs from the pinned list
- A combined row whose block 0 is not 3 heads, or whose block 1 is not 4 heads
- A combined row whose block 0 QKV still has 192 output units
- A combined row whose block 0 FFN width is not 90, or whose block 1 FFN width is not 128
- A combined row whose FLOPs or stored bytes differ from 2154688 and 504224
- Residual width other than 64
- Recovery budget other than 400
- Any NumPy and PyTorch accuracy gap above 1e-12
- CUDA selected when a CPU device was required
- One row throws. Finished rows are written and the process exits with an error

`pytest` covers the pinned row list and the published-accuracy gate, without a full Fashion-MNIST timing.

```bash
pip install -e ".[parity]"
python -m nef.transformer.block0_head_block0_ffn_runtime --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-block0-head-block0-ffn-runtime/` and, with `--publish`, `docs/report/transformer-block0-head-block0-ffn-runtime.md`. That note does not replace the NumPy block-0 same-block report or the earlier dual-kernel notes.

## Out of this experiment

An 800-step recovery, the other mixed sites, both-blocks head prune, the rest of the conversion grid, GPU timing, INT8 or low-rank of the combined net, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-block0-head-block0-ffn-runtime.md`. Both runtimes chose **ffn prune 30% + recover**, accuracy 0.8688. NumPy measured 3775.7 examples per second. PyTorch measured 11228.2. `block 0 head prune 1 + block 0 ffn prune 30% + recover` scored 0.8648 and still misses 0.8657 on both kernels. Decisions in this file were not changed after those scores. Recovery was not raised to 800 steps.
