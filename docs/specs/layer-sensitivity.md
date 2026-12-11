# Layer sensitivity, specification

This file is the specification for the next experiment. It is pinned before the run. The implementation has to satisfy it. A result that would require changing a fraction, the recovery cap, or the floor goes back for review instead of editing this file after the test set has been scored.

Version 1 compressed both hidden layers together. This experiment changes one layer and leaves the others as they were in the frozen checkpoint. The question is which layer can be shrunk and still clear the same quality floor, and how much of the network's multiply-add count that layer is.

## Pinned inputs

| Item | Value |
| --- | --- |
| Checkpoint | `experiments/runs/fashion-mnist-baseline.npz`, seed 0, weights from epoch 11 |
| Data | Official Fashion-MNIST, 60,000 train and 10,000 test, loader in `src/nef/data/fashion_mnist.py` |
| Validation holdout | 5,000 training images, 500 per class, last in file order within each class. Recovery does not train on these or on the test set |
| Baseline test accuracy | 0.8827. The command re-scores the checkpoint. If that score differs by more than 0.0001, the command exits with an error and writes no tolerance labels |
| Quality floor | 0.99 times the re-scored baseline accuracy. At 0.8827 that is 0.8739. The floor is not lowered |
| Recovery | 400 Adam steps, learning rate 0.001, batch 128, seed 0, on the 55,000 training images. Same function as version 1 |
| Timing | The version-1 protocol: batch 64, 20 warmup iterations discarded, 100 timed iterations, one BLAS thread when the runtime allows it. Throughput is timed examples divided by the sum of the timed durations. Jobs are serial |
| What is reported as practical | End-to-end latency and throughput of the whole converted network on the stated machine. Throughput is not compared with the cloud report as a pass or a fail |

The checkpoint file is not modified. Each configuration is a new copy.

## Layers

Indices are the three matrices in the frozen network.

| Index | Name | Shape | Activation | Baseline multiply-adds | Share of 218368 |
| --- | --- | --- | --- | --- | --- |
| 0 | hidden 128 | (128, 784) | ReLU | 200704 | 200704/218368 |
| 1 | hidden 64 | (64, 128) | ReLU | 16384 | 16384/218368 |
| 2 | classifier | (10, 64) | identity, the logits | 1280 | 1280/218368 |

Multiply-adds are `2 * out * in` for that matrix. Bias adds are not counted. The share is that count divided by the baseline total of 218368.

## What each conversion may change

Structured pruning deletes hidden units. A unit is scored by the L2 norm of its outgoing weights, and the smallest scores are removed with `floor(fraction * width)`. At least one unit remains. Kept units stay in their original order. Pruning layer `i` copies a smaller row set out of that layer's matrix and a smaller column set out of the next matrix. No other matrix changes shape.

The classifier is not pruned. Its ten rows are the ten classes. Deleting a row would remove a class, and accuracy against the ten labels would no longer mean the same thing. The classifier's sensitivity is measured by low-rank factorization, which keeps all ten outputs. A request to prune layer 2 raises.

Low-rank factorization replaces one chosen matrix by two thin maps, `r = max(1, floor(fraction * min(out, in)))`, with no ReLU between the factors. The bias and the original activation stay on the second factor. Every other matrix stays the original dense array. If `r` is already the full rank, that layer stays dense and the row is recorded as unchanged. It does not receive a tolerance label.

Fractions are the version-1 fractions, not a new search.

- Prune hidden 128 and hidden 64 at 10%, 20%, and 30%.
- Factor each of the three layers at 0.5 and at 0.25.

Ranks that those fractions produce:

| Layer | 0.5 | 0.25 |
| --- | ---: | ---: |
| hidden 128 | 64 | 32 |
| hidden 64 | 32 | 16 |
| classifier | 5 | 2 |

## Pre-registered shapes and multiply-adds

These are the numbers a test must match. They are properties of the shapes above.

Prune hidden 128:

| Fraction | Shapes `(out, in)` | Multiply-adds |
| --- | --- | ---: |
| 10% | (116, 784), (64, 116), (10, 64) | 198016 |
| 20% | (103, 784), (64, 103), (10, 64) | 175968 |
| 30% | (90, 784), (64, 90), (10, 64) | 153920 |

Prune hidden 64:

| Fraction | Shapes `(out, in)` | Multiply-adds |
| --- | --- | ---: |
| 10% | (128, 784), (58, 128), (10, 58) | 216712 |
| 20% | (128, 784), (52, 128), (10, 52) | 215056 |
| 30% | (128, 784), (45, 128), (10, 45) | 213124 |

Low-rank, only the named layer factored. The dense neighbors keep the shapes in the layer table.

| Layer | Fraction | Factor shapes | Multiply-adds |
| --- | --- | --- | ---: |
| hidden 128 | 0.5 | (64, 784) identity, (128, 64) ReLU | 134400 |
| hidden 128 | 0.25 | (32, 784) identity, (128, 32) ReLU | 76032 |
| hidden 64 | 0.5 | (32, 128) identity, (64, 32) ReLU | 214272 |
| hidden 64 | 0.25 | (16, 128) identity, (64, 16) ReLU | 208128 |
| classifier | 0.5 | (5, 64) identity, (10, 5) identity | 217828 |
| classifier | 0.25 | (2, 64) identity, (10, 2) identity | 217384 |

## Grid

Twenty-four configurations, plus the baseline re-score that only checks the checkpoint. Version 1's joint rows are not part of this grid and are not rerun.

Names:

- `prune hidden 128 10%`, `20%`, `30%`, and each with `+ recover`
- `prune hidden 64 10%`, `20%`, `30%`, and each with `+ recover`
- `low-rank hidden 128 0.5`, `0.25`, and each with `+ recover`
- `low-rank hidden 64 0.5`, `0.25`, and each with `+ recover`
- `low-rank classifier 0.5`, `0.25`, and each with `+ recover`

Recovery is its own row. It is extra optimization the baseline did not get, so a recovered network can score above 0.8827 for that reason. The unrecovered row is the conversion by itself.

## Tolerance labels

A label is a function of two accuracies and the floor. The code assigns it. The writeup does not relabel a cell by hand.

For one `(layer, method, fraction)` pair, let `plain` be the unrecovered test accuracy and `recovered` the recovered test accuracy.

- **high** — `plain` is at least the floor
- **medium** — `plain` is below the floor and `recovered` is at least the floor
- **low** — `recovered` is below the floor

There is one label per pair. A layer does not get a single word that hides the fraction. Agreement with the baseline is reported and is not the gate.

## Checks that fail the run

- The baseline re-score is outside 0.8827 ± 0.0001.
- A pruned or factored network does not have the shapes in the tables above.
- Pruning the classifier is accepted instead of raising.
- A configuration changes a layer that its name does not mention.
- The checkpoint arrays change.
- A cell throws. The command writes the cells that finished, names the failed one, and exits with an error. It does not drop the cell or restart the finished cells.

`pytest` covers the shape tables, the classifier refusal, the three tolerance labels, and the baseline-mismatch stop, without needing a new training run. The measurement command is:

```bash
python -m nef.sensitivity --quality-floor 0.99 --publish docs/report
```

That command does not exist until the implementation slice. This specification does not claim it has been run.

## Artifacts

A run writes `experiments/runs/sensitivity/results.csv`, which is gitignored, and with `--publish` writes `docs/report/layer-sensitivity.md`. The committed note states the hardware line, the re-scored baseline, the floor, every cell's accuracy, agreement, multiply-adds, throughput, and the tolerance label. It does not replace `docs/report/v1-fashion-mnist.md`.

## Out of this experiment

INT8, pruning both hidden layers together, stacking prune and low-rank, weight clustering, distillation, a new fraction, a longer recovery, GPU timing, and energy. Those remain later plans. A Mac measurement of this same grid can be added later as a second hardware line. It does not overwrite the first published table.

## Handoff

Status: implemented and measured once. The decisions in this file were not changed after the run.

The command is `python -m nef.sensitivity --quality-floor 0.99 --publish docs/report`. The measured note is [docs/report/layer-sensitivity.md](../report/layer-sensitivity.md).

Checks that ran: the shape tables, the classifier refusal, the three tolerance words, the baseline-mismatch stop, and one full grid on the published checkpoint. The re-score was 0.8827.
