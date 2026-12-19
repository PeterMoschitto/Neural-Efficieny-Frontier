# Transformer sensitivity PyTorch runtime, specification

This file is pinned before the run. The one-site sensitivity note timed 17 rows in NumPy only. On that run, block 1 FFN prune 30% cleared the 0.8657 floor with no recovery, block 0 FFN prune 30% needed recovery, and block 0 head prune 1 still missed after recovery. Those labels are accuracy results. This experiment rebuilds the same 17 rows and scores each one under NumPy and PyTorch in one process, so the labels are not a NumPy-only result.

PyTorch is still not the system under study for the math. Weights come from the NumPy checkpoint and the same one-site conversions and 400-step recovery as `docs/specs/transformer-sensitivity.md`.

## Pinned inputs

| Item | Value |
| --- | --- |
| Checkpoint | `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, seed 0 |
| Data | Official Fashion-MNIST |
| Rows | The 17 names in `docs/specs/transformer-sensitivity.md`, in that order |
| Recovery | 400 Adam steps, learning rate 0.001, batch 128, seed 0 |
| Baseline test accuracy | NumPy float64 re-score. Must lie within 0.0001 of 0.8744 or the command exits |
| Quality floor | 0.99 of the re-scored baseline accuracy, reported as 0.8657 |
| Timing | Batch 64, 20 discarded warmups, 100 timed iterations. NumPy first, then PyTorch, serially per row |
| Threads | One BLAS thread for NumPy when the runtime allows it. `torch.set_num_threads(1)` for the PyTorch timed loop |
| Device | CPU only. CUDA stays unused |
| Dtype | float64 |

## Published NumPy accuracies

Each row's NumPy accuracy must lie within 0.0001 of the sensitivity report:

| Row | Accuracy |
| --- | ---: |
| baseline | 0.8744 |
| block 0 ffn prune 10% | 0.8709 |
| block 0 ffn prune 10% + recover | 0.8728 |
| block 0 ffn prune 20% | 0.8640 |
| block 0 ffn prune 20% + recover | 0.8727 |
| block 0 ffn prune 30% | 0.8529 |
| block 0 ffn prune 30% + recover | 0.8691 |
| block 1 ffn prune 10% | 0.8748 |
| block 1 ffn prune 10% + recover | 0.8721 |
| block 1 ffn prune 20% | 0.8747 |
| block 1 ffn prune 20% + recover | 0.8742 |
| block 1 ffn prune 30% | 0.8744 |
| block 1 ffn prune 30% + recover | 0.8722 |
| block 0 head prune 1 | 0.8275 |
| block 0 head prune 1 + recover | 0.8644 |
| block 1 head prune 1 | 0.8516 |
| block 1 head prune 1 + recover | 0.8678 |

## Published labels

The NumPy sensitivity report labeled the pairs:

| Pair | Label |
| --- | --- |
| block 0 ffn prune 10% | high |
| block 0 ffn prune 20% | medium |
| block 0 ffn prune 30% | medium |
| block 1 ffn prune 10% | high |
| block 1 ffn prune 20% | high |
| block 1 ffn prune 30% | high |
| block 0 head prune 1 | low |
| block 1 head prune 1 | medium |

A label is high when the unrecovered row clears the floor, medium when only the recovered row does, and low when the recovered row still misses. The comparison allows `1e-12` of slack.

## What each runtime times

NumPy uses the same float64 predict path as the sensitivity note. PyTorch builds a float64 forward from the same converted parameters. Head count and FFN width come from those parameters, including a block that kept 4 heads next to a block that kept 3. Accuracy on NumPy and PyTorch must agree within absolute 1e-12 for every row. A larger gap fails the run.

Each runtime labels the eight pairs from its own accuracies. The result is whether those labels match the published NumPy labels. This note does not choose a new frontier row. Throughput is reported. `docs/report/transformer-sensitivity.md`, `docs/report/transformer.md`, and the dual-kernel frontier notes are not rewritten.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- A NumPy accuracy outside 0.0001 of the published sensitivity accuracy for that row
- A missing row, or a row whose name order differs from the pinned list
- A one-site shape, FLOP count, or byte count that differs from `docs/specs/transformer-sensitivity.md`
- Recovery budget other than 400
- Any NumPy and PyTorch accuracy gap above 1e-12
- A NumPy label that differs from the published label for that pair
- CUDA selected when a CPU device was required
- One row throws. Finished rows are written and the process exits with an error

`pytest` covers the pinned row list, the published-accuracy gate, and the published-label gate, without a full Fashion-MNIST timing.

```bash
pip install -e ".[parity]"
python -m nef.transformer.sensitivity_runtime --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-sensitivity-runtime/` and, with `--publish`, `docs/report/transformer-sensitivity-runtime.md`. That note does not replace the NumPy sensitivity report.

## Out of this experiment

A new fraction, a new recovery budget, the both-blocks frontier grid, GPU timing, INT8 or low-rank of one site, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-sensitivity-runtime.md`. NumPy and PyTorch accuracy agreed within 1e-12 on every row, and each NumPy accuracy matched the sensitivity report within 0.0001. Both runtimes assign the published labels: block 1 FFN prune 30% is high, block 0 FFN prune 30% is medium, block 0 head prune 1 is low, and block 1 head prune 1 is medium. Decisions in this file were not changed after those scores.
