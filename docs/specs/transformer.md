# Small open transformer, specification

This file is pinned before the first converted run. Version 1 measured a Fashion-MNIST MLP. This experiment builds a tiny patch transformer on the same data, freezes a seeded baseline, converts it with the same three families of techniques, and reuses the quality-floor choice: highest measured throughput among configurations that keep at least 99% of baseline test accuracy.

Quality is classification accuracy on the official Fashion-MNIST test set. Perplexity is out of this specification. The floor is relative to this transformer's own baseline, not to the MLP's 0.8827.

## Pinned architecture

| Item | Value |
| --- | --- |
| Data | Official Fashion-MNIST, same loader as version 1 |
| Input | 28×28 grayscale, flattened only after patching |
| Patches | Non-overlapping 7×7 patches → 16 tokens of 49 pixels each |
| Model width | `d_model = 64` |
| Depth | 2 encoder blocks |
| Attention | 4 heads, `d_k = d_v = 16`, scaled dot-product, no masking |
| FFN | Expand to 128 with GELU, then project back to 64 |
| Normalization | Pre-norm LayerNorm (`eps=1e-5`) before attention and before the FFN in each block; one LayerNorm after the last block before the classifier |
| Pooling | One learned class token prepended; its final state feeds the classifier |
| Classifier | Linear 64 → 10 logits |
| Positional encoding | Learned `(17, 64)` table (class token + 16 patches), added after patch projection |
| Dtype | float64 NumPy |
| Init | Seed 0. Linear layers use Xavier uniform. LayerNorm scale starts at ones and bias at zeros. Class token and position table are small normal noise (`std=0.02`) |

A forward pass is: patch → linear embed → prepend class token → add positions → block × 2 (each block: `x + Attn(LN(x))`, then `x + FFN(LN(x))`) → LN → take class token → classifier. Softmax and cross-entropy match version 1.

Multiply-adds counted for the report are the dense matmuls only (patch embed, QKV, attention out, FFN, classifier). Softmax and GELU are not counted as FLOPs in the theoretical column.

## Training (baseline freeze)

| Item | Value |
| --- | --- |
| Seed | 0 |
| Optimizer | Adam, learning rate `0.001`, batch 128 |
| Split | Same 5,000-image validation holdout as version 1 |
| Epochs | 20, early stopping patience 4 on validation accuracy |
| Checkpoint | `experiments/runs/fashion-mnist-transformer.npz` |
| Format key | `nef-transformer-v1` |

The official test set is scored once after the best validation weights are restored. That accuracy is the quality baseline for every conversion.

## Conversions

The checkpoint is immutable. Each conversion returns a new runnable model plus a record of what changed.

- **INT8, weight-only, symmetric, per-output-channel** on every dense 2-D weight matrix (patch embed, each block's QKV and output, each FFN matrix, classifier). This first transformer grid measures the dequant-to-float path only (codes expanded before the matmul). The scaled INT8 path is a follow-on, same rule as version 1. Activations stay float64. Class token, positions, and LayerNorm parameters stay float64.
- **Structured FFN prune.** Score each FFN hidden unit by the L2 norm of its outgoing weights and delete the smallest `floor(fraction * 128)` units, shrinking both FFN matrices. Fractions: 10%, 20%, 30%. Attention head count does not change in this grid.
- **Low-rank FFN.** The first published grid replaced each FFN matrix by a truncated-SVD reconstruction stored as one dense map. Explicit thin factors are specified in [transformer-ffn-factors.md](transformer-ffn-factors.md) and supersede those low-rank rows. Attention projections stay dense in this grid.
- **Recovery.** 400 Adam steps, learning rate 0.001, batch 128, seed 0, on the 55,000 training images. Prune-only and prune-plus-recovery are separate rows; same for low-rank.

Combinations in this first transformer grid: FFN prune 20% then low-rank 0.5 on the remaining FFN matrices, with and without recovery; INT8 of the recovered prune-20% model.

## Measurement protocol

Reuse the version-1 timing rules on CPU NumPy:

- Full test accuracy and agreement with the frozen transformer baseline predictions
- Batch 64, 20 discarded warmups, 100 timed iterations, one BLAS thread when possible
- Median and p95 latency, throughput as timed examples over the sum of timed durations
- Parameter bytes and dominant FLOPs from the shapes actually executed

Choice: among rows with `accuracy >= 0.99 * baseline_accuracy`, pick highest throughput. The floor is not lowered.

## Checks that fail the run

- The baseline checkpoint format is not `nef-transformer-v1`.
- Structured prune changes attention head count.
- One configuration throws; finished rows are written and the process exits with an error.

`pytest` covers patch shapes, attention shapes, a hand-checked tiny attention step, GELU, a tiny overfit, INT8 round-trip on one projection, and FFN prune shapes, without requiring a full 20-epoch train in CI.

```bash
pip install -e ".[dev,plot]"
python -m nef.transformer.train
python -m nef.transformer.bench --quality-floor 0.99 --publish docs/report
```

## Artifacts

Training writes the checkpoint under `experiments/runs/`. A measured run writes `experiments/runs/transformer-frontier/` and, with `--publish`, `docs/report/transformer.md`. That note does not replace the MLP version-1 report.

## Out of this experiment

Autoregressive language modeling, perplexity, Hugging Face weights, GPU timing of the transformer, multi-query attention, and changing the floor after seeing results. The MLP notes stay the version-1 record.

## Handoff

Status: implemented. The seed-0 baseline restored epoch 13 and reached test accuracy 0.8744. Decisions in this file were not changed after the first converted run.

Commands: `python -m nef.transformer.train` and `python -m nef.transformer.bench --quality-floor 0.99 --publish docs/report`. The measured note is [docs/report/transformer.md](../report/transformer.md).
