# Transformer sensitivity, specification

This file is pinned before the run. The published transformer grid prunes both FFN blocks by the same fraction, and it drops the same number of attention heads in both blocks. That grid chose `ffn prune 30% + recover` under the 0.8657 floor. It does not say which block carries the accuracy loss, or whether one block can take that cut by itself. This experiment changes one site and leaves the other block as it was in the frozen checkpoint.

The frozen baseline is unchanged: `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, test accuracy **0.8744**. The floor stays `0.99 * 0.8744 = 0.865656`, reported as 0.8657. The published 400-step transformer grid, the dual-kernel notes, and the 800-step notes are not rewritten.

## Pinned inputs

| Item | Value |
| --- | --- |
| Checkpoint | `experiments/runs/fashion-mnist-transformer.npz`, seed 0 |
| Data | Official Fashion-MNIST, same loader and 5,000-image validation holdout as the transformer grid |
| Baseline test accuracy | 0.8744. The command re-scores the checkpoint. If that score differs by more than 0.0001, the command exits and writes no labels |
| Quality floor | 0.99 times the re-scored baseline accuracy, reported as 0.8657. The floor is not lowered |
| Recovery | 400 Adam steps, learning rate 0.001, batch 128, seed 0, on the 55,000 training images. Same function as the transformer grid |
| Timing | Batch 64, 20 discarded warmups, 100 timed iterations, one BLAS thread when the runtime allows it. Throughput is timed examples divided by the sum of the timed durations |
| Dtype | NumPy float64 on CPU |

The checkpoint file is not modified. Each configuration is a new copy.

## Sites

Blocks are indexed 0 and 1, in forward order.

| Site | What changes | What stays |
| --- | --- | --- |
| block 0 FFN | FFN hidden width of block 0 only | block 1 FFN, both attention maps, residual width 64 |
| block 1 FFN | FFN hidden width of block 1 only | block 0 FFN, both attention maps, residual width 64 |
| block 0 heads | Drop 1 of 4 heads in block 0 only | block 1 stays at 4 heads, both FFNs unchanged |
| block 1 heads | Drop 1 of 4 heads in block 1 only | block 0 stays at 4 heads, both FFNs unchanged |

An FFN unit is scored by the L2 norm of its outgoing weights in that block's second FFN map. The smallest `floor(fraction * 128)` units are removed. At least one unit remains. Kept units stay in their original order. Fractions are the published fractions: 10%, 20%, and 30%.

A head is scored by the L2 norm of its columns in that block's `W_o`. The lowest-scoring head is dropped. Residual width stays 64 and head width stays 16. The other block is not rescored from the pruned network; each conversion starts from the frozen baseline.

Head prune 2, low-rank of one site, INT8 of one site, and pruning both blocks together are outside this grid. The both-blocks rows already live in `docs/report/transformer.md`.

## Pre-registered shapes and counts

These numbers are properties of the shapes. A test must match them. Baseline FLOPs are 2477824. Baseline stored bytes are 576592.

| Conversion | Kept FFN width | Heads | FLOPs | Bytes |
| --- | ---: | --- | ---: | ---: |
| block 0 or block 1 FFN prune 10% | 116 in that block, 128 in the other | 4 and 4 | 2425600 | 564208 |
| block 0 or block 1 FFN prune 20% | 103 in that block, 128 in the other | 4 and 4 | 2369024 | 550792 |
| block 0 or block 1 FFN prune 30% | 90 in that block, 128 in the other | 4 and 4 | 2312448 | 537376 |
| block 0 head prune 1 | 128 and 128 | 3 and 4 | 2320064 | 543440 |
| block 1 head prune 1 | 128 and 128 | 4 and 3 | 2320064 | 543440 |

For a one-block head drop, that block's fused QKV is `(144, 64)` and `W_o` is `(64, 48)`. The untouched block stays `(192, 64)` and `(64, 64)`.

## Rows in this run

In this order:

- `baseline`
- `block 0 ffn prune 10%`, then the same name with ` + recover`
- `block 0 ffn prune 20%`, then ` + recover`
- `block 0 ffn prune 30%`, then ` + recover`
- `block 1 ffn prune 10%`, then ` + recover`
- `block 1 ffn prune 20%`, then ` + recover`
- `block 1 ffn prune 30%`, then ` + recover`
- `block 0 head prune 1`, then ` + recover`
- `block 1 head prune 1`, then ` + recover`

That is 17 rows. Recovery is 400 steps on every recovered row.

## Labels

A pair is the unrecovered row and the recovered row of the same site and the same cut.

- **high** when the unrecovered row clears the floor
- **medium** when the unrecovered row misses and the recovered row clears
- **low** when the recovered row still misses

The comparison allows `1e-12` of slack, the same slack the existing floor uses. A site does not get one word that hides the fraction.

## Measurement protocol

NumPy float64 on CPU. Accuracy and agreement use the full test set, after the configuration is frozen. The test set does not choose the fractions, the head count, or the recovery cap.

Latency times one batch of 64 test images. Throughput is reported. This note does not replace the transformer frontier choice.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- A missing row, or a row whose name order differs from the pinned list
- An FFN-prune row whose untouched block does not keep FFN width 128
- An FFN-prune row whose pruned block width is not 116, 103, or 90
- A head-prune row whose untouched block is not 4 heads, or whose pruned block is not 3 heads
- A head-prune row whose pruned QKV still has 192 output units
- Residual width other than 64, or head width other than 16
- FLOPs or stored bytes that differ from the table above
- Recovery budget other than 400
- One configuration throws. Finished rows are written and the process exits with an error

`pytest` covers the pinned row names, the one-site shapes, the FLOP counts, the labels, and that a one-block recovery step keeps those shapes on a tiny net. CI does not run the Fashion-MNIST timing.

```bash
python -m nef.transformer.sensitivity --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-sensitivity/` and, with `--publish`, `docs/report/transformer-sensitivity.md`. That note does not replace `docs/report/transformer.md`.

## Out of this experiment

A new fraction, head prune 2 of one block, low-rank or INT8 of one site, both-blocks conversions, 800-step recovery, PyTorch re-time, GPU timing, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-sensitivity.md`. Block 1 FFN prune 30% scored 0.8744 with no recovery and is high. Block 0 FFN prune 30% scored 0.8529 and 0.8691 after recovery, so that pair is medium. Block 0 head prune 1 recovered to 0.8644 and is low. Block 1 head prune 1 recovered to 0.8678 and is medium. The published transformer choice is unchanged. Decisions in this file were not changed after those scores.
