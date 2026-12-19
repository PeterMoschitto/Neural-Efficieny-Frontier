# Transformer attention-head prune, specification

This file is pinned before the run. Earlier transformer grids left the 4-head attention block unchanged. This experiment drops whole heads, shrinks the QKV and output maps that actually run, and reuses the quality-floor rule.

The frozen baseline is unchanged: `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, test accuracy **0.8744**. The floor stays `0.99 * 0.8744 = 0.865656`. Residual width stays `d_model = 64`. Head width stays `d_head = 16`.

## What is pruned

Each block is scored and pruned on its own. Head `h` owns:

- Q rows, K rows, and V rows `[h * 16 : (h + 1) * 16]` inside the fused QKV map
- the matching 16 columns of the attention output map `W_o`

The score of a head is the L2 norm of those `W_o` columns. Drop the lowest-scoring heads. Keep at least one head per block. Remaining heads stay in their original left-to-right order.

After a drop, the block no longer has 4 heads. Fused QKV becomes `(3 * kept * 16, 64)`. `W_o` becomes `(64, kept * 16)`. LayerNorm, residual adds, FFN, patch embed, and the classifier are unchanged.

## Grid rows added

Keep the existing transformer grid (including explicit FFN factors and scaled INT8). Add:

- `head prune 1` — drop 1 of 4 heads per block
- `head prune 1 + recover`
- `head prune 2` — drop 2 of 4 heads per block
- `head prune 2 + recover`

Recovery stays 400 Adam steps, learning rate `0.001`, batch 128, seed 0. Do not combine head prune with FFN prune or low-rank in this experiment. INT8 of a head-pruned net is out of this grid.

## Theoretical FLOPs

Dominant FLOPs use the shapes that run. QKV and `W_o` count the shrunk maps. Attention score and value products count `kept` heads, not 4. FFN, patch, and classifier counts are unchanged.

## Measurement protocol

Same as `docs/specs/transformer.md`: batch 64, 20 warmups, 100 timed iterations, one BLAS thread when possible, quality floor 0.99 of the transformer baseline. Stored bytes count the float64 parameters that remain.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- A head-prune row whose QKV still has 192 output units
- Head prune that changes residual width or `d_head`

`pytest` covers: dropping one head shrinks QKV/`W_o` and leaves FFN shapes; a pruned net still predicts; FLOPs fall; recovery can take a step on a 3-head net.

```bash
python -m nef.transformer.bench --quality-floor 0.99 --publish docs/report
```

## Artifacts

Updates `docs/report/transformer.md` and `experiments/runs/transformer-frontier/`. Does not rewrite the MLP version-1 report.

## Out of this experiment

PyTorch re-time of the transformer grid, GPU timing, combining head prune with other conversions, changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer.md`. Head prune 1 + recover scored 0.8626, under the floor. Choice under the floor remains **ffn prune 30% + recover**. Decisions in this file were not changed after those scores.
