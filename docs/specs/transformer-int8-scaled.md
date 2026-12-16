# Transformer scaled INT8, specification

This file is pinned before the run. The first transformer grid measured INT8 only as **dequant-to-float**: codes expanded to float64, then the ordinary matmul. Version 1 of the MLP also timed a **scaled** path (`(x @ codes.T) * scale + bias`). This experiment adds that scaled path for the patch transformer.

The frozen baseline is unchanged: `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, test accuracy **0.8744**. The floor stays `0.99 * 0.8744 = 0.865656`.

## What is quantized

Weight-only, symmetric, per-output-channel INT8 on every dense 2-D weight:

- patch embed
- each block: QKV, attention output, FFN expand, FFN project
- classifier

Class token, position table, LayerNorm scales/biases, and all linear biases stay float64. Activations stay float64. Softmax and GELU are unchanged.

## Paths

| Name | Execution |
| --- | --- |
| `int8 dequant` | Already in the first grid: expand codes to float, then float matmul |
| `int8 scaled` | New: for each quantized linear, `(x @ codes.astype(float64).T) * scale + bias` |

Accuracy for both paths is scored with that path’s predict function on the full test set. Agreement uses the float baseline predictions.

## Grid rows added

Keep the existing transformer grid. Add:

- `int8 scaled` on the baseline weights
- `int8 scaled of ffn prune 20% + recover` on the same recovered prune-20% net already used for dequant INT8

Do not invent new prune fractions or recovery budgets. Recovery stays 400 Adam steps when building that recovered net.

## Measurement protocol

Same as `docs/specs/transformer.md`: batch 64, 20 warmups, 100 timed iterations, one BLAS thread when possible, quality floor 0.99 of the transformer baseline. Stored bytes for INT8 rows count int8 codes + float64 scales + float64 biases of the quantized matrices (plus the float parameters that were never quantized). FLOPs stay the float shape counts.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- On a tiny random net, scaled and dequant probabilities differ by more than `1e-9` absolute when both use the same codes and scales
- A scaled row stores float-expanded weights instead of int8 codes

`pytest` covers quantize/dequant agreement on a hand linear, scaled vs dequant on a tiny transformer batch, and stored-byte accounting for one quantized matrix.

```bash
python -m nef.transformer.bench --quality-floor 0.99 --publish docs/report
```

## Artifacts

Updates `docs/report/transformer.md` and `experiments/runs/transformer-frontier/`. Does not rewrite the MLP version-1 report.

## Out of this experiment

Explicit FFN factors (separate PR), attention-head pruning, GPU timing, changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer.md` and `experiments/runs/transformer-frontier/`. Scaled and dequant agree on the test set for the added rows; choice under the floor remains **ffn prune 30% + recover**. Decisions in this file are not changed after those scores.
