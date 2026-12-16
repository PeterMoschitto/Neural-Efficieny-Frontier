# Transformer explicit FFN factors, specification

This file is pinned before the re-measurement. The first transformer grid replaced each FFN matrix by a truncated-SVD **reconstruction** stored as one dense map. Latency and FLOPs therefore barely moved. This experiment stores the factors themselves and executes them as two thin matmuls per original matrix, with **no GELU between the factors of one matrix**.

The frozen baseline checkpoint is unchanged (`nef-transformer-v1`, test accuracy 0.8744). Quality is still classification accuracy. The floor stays `0.99 * 0.8744 = 0.865656`.

## What changes in the forward graph

For an FFN expand `W1` of shape `(d_ff, d_model)` and project `W2` of shape `(d_model, d_ff)`:

\[
r_1 = \max\bigl(1, \lfloor f \cdot \min(d_\mathrm{ff}, d_\mathrm{model})\rfloor\bigr), \qquad
r_2 = \max\bigl(1, \lfloor f \cdot \min(d_\mathrm{model}, d_\mathrm{ff})\rfloor\bigr).
\]

SVD gives `W1 ≈ B1 A1` and `W2 ≈ B2 A2` with

| Factor | Shape |
| --- | --- |
| `A1` | `(r1, d_model)` |
| `B1` | `(d_ff, r1)` |
| `A2` | `(r2, d_ff)` |
| `B2` | `(d_model, r2)` |

Bias of the expand stays on `B1`. Bias of the project stays on `B2`. The residual FFN path is:

`LN(x) → A1 → B1 → GELU → A2 → B2 → add`.

There is no GELU between `A1` and `B1`, and none between `A2` and `B2`.

When `r` equals full rank, that matrix stays a single dense map.

## Theoretical FLOPs

Dominant FLOPs count the matmuls that run. A factored expand costs `2 · seq · (r1·d_model + d_ff·r1)` instead of `2 · seq · d_ff · d_model`. Same rule for the project map. Attention, patch embed, and classifier counts are unchanged.

## Grid

Same names as the first transformer note, but every `ffn low-rank …` row and every combination that applies low-rank uses explicit factors:

- `ffn low-rank 0.5` / `0.25` (± recover)
- `ffn prune 20% + low-rank 0.5` (± recover)

Prune-only and INT8 dequant rows are re-timed in the same run so the table stays one protocol. Recovery is again 400 Adam steps on the training split, learning rate `0.001`, batch 128, seed 0. Factored parameters are what recovery updates.

## Checks that fail the run

- GELU appears between the two factors of one matrix.
- A low-rank row reports FLOPs equal to the dense FFN when `r < full rank`.
- Baseline re-score differs from 0.8744 by more than 0.0001.

`pytest` covers factor shapes, a hand-checked tiny SVD factor path matching the reconstructed product on a random token batch (abs `1e-9`), FLOP decrease at half rank, and “no GELU between factors” by inspecting the activation list.

```bash
python -m nef.transformer.bench --quality-floor 0.99 --publish docs/report
```

## Artifacts

Overwrites `docs/report/transformer.md` and `experiments/runs/transformer-frontier/` with the factored measurement. The original reconstruction limitation is recorded in the learning note as superseded for low-rank rows.

## Out of this experiment

Scaled INT8 for the transformer, attention-head pruning, GPU timing, and changing the floor.

## Handoff

Status: implemented and measured. Explicit factors cut FLOPs; on this NumPy CPU path they did not beat FFN prune on throughput. The floor choice remains **ffn prune 30% + recover** at 3700.9 examples per second.

The command is `python -m nef.transformer.bench --quality-floor 0.99 --publish docs/report`. The note is [docs/report/transformer.md](../report/transformer.md).
