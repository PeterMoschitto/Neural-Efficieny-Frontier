# A small patch transformer

Version 1 answered the efficiency question for a multilayer perceptron. The same question needs a second architecture before the protocol can claim it is not MLP-specific. This note is the derivation home for a tiny Vision-Transformer-style classifier on Fashion-MNIST.

The specification is [docs/specs/transformer.md](../specs/transformer.md). The measured note lands at [docs/report/transformer.md](../report/transformer.md) after `python -m nef.transformer.bench --publish docs/report`.

## Tokens

A 28×28 image is split into 16 non-overlapping 7×7 patches. Each patch is a vector of 49 pixels. A linear map sends that vector to `d_model = 64`. A learned class token is prepended, and a learned position table of length 17 is added. The sequence length is fixed.

## Attention

For queries, keys, and values of shape `(batch, heads, seq, d_head)`,

\[
\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_\mathrm{head}}}\right)V.
\]

Four heads share one fused QKV matrix of shape `(192, 64)` and one output matrix `(64, 64)`. Softmax runs over the key axis of each query.

## Block

Each of the two encoder blocks is pre-norm:

\[
x \leftarrow x + \mathrm{Attn}(\mathrm{LN}(x)), \qquad
x \leftarrow x + \mathrm{FFN}(\mathrm{LN}(x)).
\]

The FFN expands to 128 with GELU, then projects back to 64. After the last block, one LayerNorm feeds the class token into a linear classifier of shape `(10, 64)`.

## What is measured

The quality floor is again 99% of this model's own test accuracy. The seed-0 baseline restored epoch 13 at test accuracy 0.8744. Conversions are INT8 dequant and scaled INT8 of every dense 2-D weight, structured FFN width pruning, explicit thin FFN factors, structured attention-head pruning, short Adam recovery, and a few combinations. Under the floor the choice remains **ffn prune 30% + recover**.

## Explicit FFN factors

The first published low-rank rows stored a truncated-SVD reconstruction as one dense matrix, so FLOPs and latency barely moved. The follow-on specification [transformer-ffn-factors.md](../specs/transformer-ffn-factors.md) executes `A` then `B` for each FFN map, with GELU only after the expand pair. That is the measurement that can show whether rank reduction helps on this runtime.

## Attention-head prune

A head owns 16 of the concatenated Q, K, and V units and the matching columns of `W_o`. Dropping a head shrinks those maps; residual width stays 64. Spec: [transformer-head-prune.md](../specs/transformer-head-prune.md). On the measured run, dropping one head and recovering reached 0.8626, just under the 0.8657 floor. Combining that head drop with FFN prune 30% is faster after recovery and lands at the same 0.8626. Spec: [transformer-head-ffn-prune.md](../specs/transformer-head-ffn-prune.md).

## Scaled INT8

Dequant expands codes to float before the matmul. Scaled keeps the codes as int8 storage and applies the per-channel scale after the product with float activations. On this NumPy float64 CPU path both score the same accuracy; scaled stores far fewer bytes and is a little slower. Neither claims an integer GEMM. Spec: [transformer-int8-scaled.md](../specs/transformer-int8-scaled.md).

## What this does not say

This is not a language model and does not report perplexity. It is not Hugging Face. The dual-kernel check is [18-transformer-pytorch-runtime.md](18-transformer-pytorch-runtime.md), re-timed on the combination grid in [20-transformer-pytorch-combined-grid.md](20-transformer-pytorch-combined-grid.md). The 800-step recovery of the two near misses is [21-transformer-longer-recovery.md](21-transformer-longer-recovery.md), re-timed under PyTorch in [22-transformer-longer-recovery-runtime.md](22-transformer-longer-recovery-runtime.md). One-site sensitivity is [23-transformer-sensitivity.md](23-transformer-sensitivity.md), re-timed under PyTorch in [24-transformer-sensitivity-runtime.md](24-transformer-sensitivity-runtime.md). The 800-step recovery of the block-0 head miss is [25-transformer-block0-head-recovery.md](25-transformer-block0-head-recovery.md), re-timed under PyTorch in [26-transformer-block0-head-recovery-runtime.md](26-transformer-block0-head-recovery-runtime.md). Combining that head drop with a block-1 FFN prune is [27-transformer-block0-head-block1-ffn.md](27-transformer-block0-head-block1-ffn.md), re-timed under PyTorch in [28-transformer-block0-head-block1-ffn-runtime.md](28-transformer-block0-head-block1-ffn-runtime.md). Combining the block-1 head drop with the block-1 FFN prune is [29-transformer-block1-head-block1-ffn.md](29-transformer-block1-head-block1-ffn.md), re-timed under PyTorch in [30-transformer-block1-head-block1-ffn-runtime.md](30-transformer-block1-head-block1-ffn-runtime.md). Combining the block-0 head drop with the block-0 FFN prune is [31-transformer-block0-head-block0-ffn.md](31-transformer-block0-head-block0-ffn.md), re-timed under PyTorch in [32-transformer-block0-head-block0-ffn-runtime.md](32-transformer-block0-head-block0-ffn-runtime.md). Combining the block-1 head drop with the block-0 FFN prune is [33-transformer-block1-head-block0-ffn.md](33-transformer-block1-head-block0-ffn.md), re-timed under PyTorch in [34-transformer-block1-head-block0-ffn-runtime.md](34-transformer-block1-head-block0-ffn-runtime.md). The 800-step recovery of the two combination misses is [35-transformer-combination-longer-recovery.md](35-transformer-combination-longer-recovery.md), re-timed under PyTorch in [36-transformer-combination-longer-recovery-runtime.md](36-transformer-combination-longer-recovery-runtime.md). The transformer GPU protocol is [37-transformer-gpu.md](37-transformer-gpu.md); this host published a no-CUDA status note rather than inventing device timings. INT8 of the floor choice is [38-transformer-int8-choice.md](38-transformer-int8-choice.md); both INT8 paths clear the floor, and scaled INT8 is faster than the float choice in that NumPy run. The dual-kernel re-time is [39-transformer-int8-choice-runtime.md](39-transformer-int8-choice-runtime.md); both runtimes pick dequant INT8. Low-rank of the floor choice is [40-transformer-lowrank-choice.md](40-transformer-lowrank-choice.md); both factor fractions miss the floor without post-factor recovery, so that NumPy run keeps the float recovered prune. The dual-kernel re-time is [41-transformer-lowrank-choice-runtime.md](41-transformer-lowrank-choice-runtime.md); both runtimes keep that float choice, and the NumPy-only low-rank speed win does not survive. A second 400-step recovery of those factored nets is [42-transformer-lowrank-choice-recovery.md](42-transformer-lowrank-choice-recovery.md); accuracy rises to 0.8630 and 0.8639 and still misses the floor, so that NumPy run keeps the float recovered prune. The dual-kernel re-time is [43-transformer-lowrank-choice-recovery-runtime.md](43-transformer-lowrank-choice-recovery-runtime.md); both runtimes keep that float choice. An 800-step recovery of those factored nets is [44-transformer-lowrank-choice-longer-recovery.md](44-transformer-lowrank-choice-longer-recovery.md); both fractions clear the floor, and this NumPy run chooses the 800-step 0.25 row. The dual-kernel re-time is [45-transformer-lowrank-choice-longer-recovery-runtime.md](45-transformer-lowrank-choice-longer-recovery-runtime.md); both runtimes keep the float choice, and the NumPy-only speed win does not survive. INT8 of the other recovered head-and-FFN combinations is [46-transformer-int8-recovered-combinations.md](46-transformer-int8-recovered-combinations.md); both paths clear the floor, and this NumPy run chooses dequant INT8 of the 800-step combined row. The dual-kernel re-time is [47-transformer-int8-recovered-combinations-runtime.md](47-transformer-int8-recovered-combinations-runtime.md); both runtimes keep that dequant choice. INT8 of the recovered single-site rows is [48-transformer-int8-recovered-single-site.md](48-transformer-int8-recovered-single-site.md); both paths clear the floor, and this NumPy run keeps the float recovered prune. The dual-kernel re-time is [49-transformer-int8-recovered-single-site-runtime.md](49-transformer-int8-recovered-single-site-runtime.md); both runtimes keep that float choice. INT8 of the factored rows is [50-transformer-int8-factored.md](50-transformer-int8-factored.md); both paths clear the floor, and this NumPy run chooses dequant INT8 of the 800-step 0.25 factored row. The dual-kernel re-time is [51-transformer-int8-factored-runtime.md](51-transformer-int8-factored-runtime.md); both kernels keep the clear, and the two runtimes choose different rows of that factored net. The choice synthesis is [52-transformer-choice-synthesis.md](52-transformer-choice-synthesis.md); both runtimes choose `int8 of head prune 1 + ffn prune 30% + recover 800`. The synthesis GPU protocol is [53-transformer-choice-synthesis-gpu.md](53-transformer-choice-synthesis-gpu.md); this host published a no-CUDA status note rather than inventing device timings. The repeat timing is [54-transformer-choice-repeat.md](54-transformer-choice-repeat.md); the INT8 and float versions of the combined row differ by less than 0.1%.
