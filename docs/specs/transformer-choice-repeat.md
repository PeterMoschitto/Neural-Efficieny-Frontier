# Transformer choice repeat timing, specification

This file is pinned before the run. `docs/report/transformer-choice-synthesis.md` timed the seven synthesis rows once each, in a fixed order, and both runtimes chose `int8 of head prune 1 + ffn prune 30% + recover 800`. That row led the float version of the same net by 0.2% on NumPy and 2.0% on PyTorch. Dequant INT8 runs the same float shapes as the net it came from, and each INT8 row was timed directly after its float row. This experiment times the same seven rows over repeated rounds in a balanced order and reports which differences survive that repetition.

The frozen baseline is unchanged: `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, test accuracy **0.8744**. The floor stays `0.99 * 0.8744 = 0.865656`, reported as 0.8657. The synthesis note and every earlier note stay as they were published.

## Rows

The seven rows of `docs/specs/transformer-choice-synthesis.md`, rebuilt once with the same conversions and recovery budgets. Their published accuracies, shapes, FLOPs, and float bytes are the ones pinned there. The same rebuilt rows are used in every round.

## Measurement protocol

CPU float64. Each row is scored once on the full test set under NumPy and PyTorch before any timing. NumPy and PyTorch accuracy must agree within absolute 1e-12. Each NumPy accuracy must lie within 0.0001 of that row's published accuracy.

There are 14 rounds. In each round every row is timed once under each runtime with the existing loop: one batch of 64 test images, 20 discarded warmups, 100 timed iterations, one BLAS thread for NumPy when the runtime allows it, and `torch.set_num_threads(1)` for PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA stays unused.

The row order in each round follows a Williams balanced design for seven rows. Across the 14 rounds each row takes each of the seven positions exactly twice, and each ordered pair of rows is adjacent within a round exactly twice. A generator seeded with 0 assigns the rows to the design's labels and shuffles the order of the 14 rounds. On even-numbered rounds, counting from 0, NumPy is timed before PyTorch for each row. On odd-numbered rounds PyTorch is timed first.

## Summary per runtime

For each row and runtime the note reports the median, the 25th and 75th percentiles, the minimum, and the maximum of the 14 round throughputs. It also counts the rounds in which that row had the highest throughput among the rows that clear the floor.

The leader is the qualifying row with the highest median throughput. A tie in the median goes to the higher accuracy, as in the existing selection.

## Distinguishing rows

For every other qualifying row, the note divides the leader's throughput by that row's throughput in the same round, giving 14 paired ratios. It reports the median ratio and a 95% percentile bootstrap interval of that median, from 10,000 resamples of the rounds with replacement. The bootstrap generator is seeded with 0 and restarts from that seed for every comparison.

The leader is **distinguishably faster** than a row when the lower end of that interval is above 1. Otherwise the row is **not distinguished** from the leader. The top group of a runtime is the leader plus every row not distinguished from it.

The same paired comparison is reported for each dequant INT8 row against the float row it came from, as INT8 throughput divided by float throughput. An interval entirely above 1 says the INT8 row is faster, an interval entirely below 1 says the float row is faster, and an interval that contains 1 says the pair is not distinguished.

## What the note concludes

- If both runtimes have the same leader and each top group holds only that leader, the note confirms that row as the transformer choice.
- Otherwise the note names each runtime's top group and the rows that belong to both top groups. It does not name a single confirmed choice.

The floor is not lowered. The README and the dashboard state this conclusion beside the earlier synthesis choice.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- A NumPy accuracy outside 0.0001 of the published accuracy for that row
- Any NumPy and PyTorch accuracy gap above 1e-12
- A missing row or a shape other than the synthesis table
- A schedule that breaks the position or adjacency balance
- A throughput that is not finite and positive
- `--publish` with a floor, batch size, warmup, iteration count, or round count other than the pinned values
- One timing throws. Finished timings are written and the process exits with an error

`pytest` covers the schedule balance, the summary, the paired comparison, the conclusion, and the publish gate, without a full Fashion-MNIST timing.

```bash
pip install -e ".[parity]"
python -m nef.transformer.choice_repeat --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-choice-repeat/rounds.csv` and `report.md`, and, with `--publish`, `docs/report/transformer-choice-repeat.md`.

## Out of this experiment

New conversions, new recovery budgets, scaled INT8, other batch sizes, other thread counts, other machines, retraining with another seed, and GPU timing.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-choice-repeat.md`. Accuracies matched the published table. The NumPy top group is `int8 of head prune 1 + ffn prune 30% + recover 800` and `head prune 1 + ffn prune 30% + recover 800`, 0.06% apart with an interval of -0.02% to +0.14%. The PyTorch top group is `head prune 1 + ffn prune 30% + recover 800` alone, 0.07% ahead of its INT8 version with an interval of +0.02% to +0.23%. The note does not confirm a single transformer choice. The float combined row is the only row in both top groups. Decisions in this file were not changed after those timings.
