# Transformer choice synthesis, specification

This file is pinned before the run. The published transformer table chooses `ffn prune 30% + recover`. Later dual-kernel notes kept that table unchanged, and several of those notes measured a faster row that still cleared the 0.8657 floor. Those later tables were timed in separate processes, so they do not name one transformer choice. This experiment rebuilds the published choice and every later row that already cleared the floor and already beat that choice on both kernels, then times them under NumPy and PyTorch in one process.

The frozen baseline is unchanged: `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, test accuracy **0.8744**. The floor stays `0.99 * 0.8744 = 0.865656`, reported as 0.8657. `docs/report/transformer.md` and the later notes are not rewritten.

## Rows in this run

A later row is included when its published accuracy is at least 0.8657 and at least one dual-kernel note measured it faster than the same-run `ffn prune 30% + recover` on both NumPy and PyTorch.

| Row | Why it is included | Published accuracy | Source note |
| --- | --- | ---: | --- |
| baseline | Reference | 0.8744 | `docs/report/transformer.md` |
| ffn prune 30% + recover | Published transformer choice, 400 steps | 0.8688 | `docs/report/transformer.md` |
| int8 of ffn prune 30% + recover | Faster than the float choice on both kernels | 0.8691 | `docs/report/transformer-int8-choice-runtime.md` |
| head prune 1 + ffn prune 30% + recover 800 | Faster than the float choice on both kernels | 0.8678 | `docs/report/transformer-longer-recovery-runtime.md` |
| int8 of head prune 1 + ffn prune 30% + recover 800 | Faster than the float choice on both kernels | 0.8685 | `docs/report/transformer-int8-recovered-combinations-runtime.md` |
| ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | Faster than the float choice on both kernels in the factored INT8 runtime. The earlier longer post-factor runtime measured it slower on both kernels | 0.8683 | `docs/report/transformer-int8-factored-runtime.md` |
| int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | Faster than the float choice on both kernels | 0.8678 | `docs/report/transformer-int8-factored-runtime.md` |

That is 7 rows. Scaled INT8 rows are left out: no scaled row beat the float choice on both kernels. Rows that cleared the floor and stayed slower than the float choice on both kernels are left out. The 800-step post-factor recovery starts from the factored net, after 400 steps on the pruned net. The combined 800-step row recovers 800 steps from the converted net. No recovery runs after quantization.

Dequant INT8 keeps the float shapes of its recovered net. A factored row keeps four FFN maps. GELU stays only after the expand pair.

## Shapes

| Row | FLOPs | Float bytes |
| --- | ---: | ---: |
| ffn prune 30% + recover | 2147072 | 498160 |
| int8 of ffn prune 30% + recover | 2147072 | 498160 |
| head prune 1 + ffn prune 30% + recover 800 | 1831552 | 431856 |
| int8 of head prune 1 + ffn prune 30% + recover 800 | 1831552 | 431856 |
| ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 1698816 | 393200 |
| int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 1698816 | 393200 |

The combined rows keep 3 heads and FFN width 90 in both blocks. The factored rows keep 4 heads, expand width 90, and rank 16. Residual width stays 64.

## Measurement protocol

CPU float64. Batch 64, 20 discarded warmups, 100 timed iterations. NumPy first, then PyTorch, serially per row. One BLAS thread for NumPy when the runtime allows it. `torch.set_num_threads(1)` for the PyTorch timed loop. CUDA stays unused. Accuracy on NumPy and PyTorch must agree within absolute 1e-12 for every row.

Each row's NumPy accuracy must lie within 0.0001 of the published accuracy in the table above.

## Choice

Each runtime picks the highest throughput among these 7 rows whose test accuracy is at least the floor. The floor is not lowered. If both runtimes pick the same row, that row is the transformer choice this note reports. If the choices differ, the note names both and does not collapse them. The published transformer table keeps its 400-step choice.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- A NumPy accuracy outside 0.0001 of the published accuracy for that row
- A missing row, or a row whose name order differs from the pinned list
- A shape, FLOP count, or float byte count other than the pinned table
- A factored row whose FFN is not four maps
- A dequant INT8 row that does not keep the float byte count of its recovered net
- Any NumPy and PyTorch accuracy gap above 1e-12
- One row throws. Finished rows are written and the process exits with an error

`pytest` covers the pinned row list and the published-accuracy gate, without a full Fashion-MNIST timing.

```bash
pip install -e ".[parity]"
python -m nef.transformer.choice_synthesis --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-choice-synthesis/` and, with `--publish`, `docs/report/transformer-choice-synthesis.md`.

## Out of this experiment

A new recovery budget, INT8 of a row that has not already beaten the float choice on both kernels, scaled INT8, GPU timing, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-choice-synthesis.md`. NumPy accuracies matched the published table. Both runtimes chose **int8 of head prune 1 + ffn prune 30% + recover 800**, accuracy 0.8685. NumPy measured 3844.0 examples per second. PyTorch measured 12970.5. The same-run float reference `ffn prune 30% + recover` measured 3745.3 on NumPy and 11118.8 on PyTorch. The float 800-step combined row, the 800-step 0.25 factored row, and dequant INT8 of that factored row also cleared the floor and stayed faster than the float reference on both kernels. Dequant INT8 of the float reference cleared the floor; the kernels disagreed on whether it was faster than that reference. The published transformer table is unchanged. Decisions in this file were not changed after those scores.
