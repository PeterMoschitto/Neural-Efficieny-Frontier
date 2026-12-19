# Transformer head prune plus FFN prune, specification

This file is pinned before the run. Head prune alone cuts attention FLOPs, and dropping one head then recovering stopped at 0.8626, under the floor. FFN prune 30% plus recovery is the current choice under that floor. This experiment applies both shrinks to the same frozen transformer and asks whether the combined net can keep the FFN speed while clearing the floor.

The frozen baseline is unchanged: `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, test accuracy **0.8744**. The floor stays `0.99 * 0.8744 = 0.865656`. Residual width stays `d_model = 64`. Head width stays `d_head = 16`.

## What is combined

Both scores are taken from the frozen baseline, not from a net that has already been shrunk.

- Head prune uses the rule in `docs/specs/transformer-head-prune.md`: drop the lowest L2 heads of `W_o`, keep at least one head, keep original head order.
- FFN prune uses the existing 30% rule: drop the lowest L2 FFN hidden units by the columns of the project map, keep at least one unit.

Apply head prune first, then FFN prune. The two maps do not share weights, so the kept heads and kept FFN units are the same units the separate conversions keep. LayerNorm, patch embed, positions, class token, and the classifier stay as in the baseline. Low-rank factors and INT8 are not applied to the combined net.

## Grid rows added

Keep the existing transformer grid. Add:

- `head prune 1 + ffn prune 30%`
- `head prune 1 + ffn prune 30% + recover`
- `head prune 2 + ffn prune 30%`
- `head prune 2 + ffn prune 30% + recover`

Recovery stays 400 Adam steps, learning rate `0.001`, batch 128, seed 0. Do not add other FFN fractions, low-rank combinations, or INT8 of a combined net in this experiment.

## Theoretical FLOPs

Dominant FLOPs use the shapes that run. QKV, `W_o`, and attention products count the kept heads. FFN counts the kept hidden width. A combined row must have fewer FLOPs than the matching head-prune row and fewer FLOPs than `ffn prune 30%`.

## Measurement protocol

Same as `docs/specs/transformer.md`: batch 64, 20 warmups, 100 timed iterations, one BLAS thread when possible, quality floor 0.99 of the transformer baseline. Stored bytes count the float64 parameters that remain. The choice is the highest throughput among rows that clear the floor. The floor is not lowered.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- A combined row whose head count is not `4 - n_drop`
- A combined row whose FFN hidden width is not the width of `ffn prune 30%`
- A combined row whose QKV still has 192 output units
- Head prune that changes residual width or `d_head`

`pytest` covers: the combined net shrinks both attention maps and FFN width; it still predicts; FLOPs fall below either conversion alone; recovery can take a step on the combined net.

```bash
python -m nef.transformer.bench --quality-floor 0.99 --publish docs/report
```

## Artifacts

Updates `docs/report/transformer.md` and `experiments/runs/transformer-frontier/`. Does not rewrite the MLP version-1 report or the transformer PyTorch-runtime note. That dual-kernel note remains the measurement of the grid before these combination rows.

## Out of this experiment

PyTorch re-time of the expanded grid, GPU timing, combining head prune with low-rank or INT8, a longer recovery, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer.md`. Head prune 1 + FFN prune 30% + recover scored 0.8626 at 3852.4 examples per second, under the floor. Choice under the floor remains **ffn prune 30% + recover**. Decisions in this file were not changed after those scores.
