# The mixed-site rows under PyTorch

The NumPy mixed-site run cleared the recovered combination and still chose `ffn prune 30% + recover`. That ranking had not been timed under a second kernel. This note is the re-time of the same six rows.

The specification is [docs/specs/transformer-block0-head-block1-ffn-runtime.md](../specs/transformer-block0-head-block1-ffn-runtime.md). The table is [the mixed-site PyTorch-runtime report](../report/transformer-block0-head-block1-ffn-runtime.md).

## What survived

Accuracy matched NumPy within 1e-12 on all six rows, and each NumPy accuracy matched the published mixed-site note within 0.0001.

Both runtimes choose **ffn prune 30% + recover**. Accuracy is 0.8688. NumPy measured 3,748.6 examples per second. PyTorch measured 11,012.8.

In the same run, `block 0 head prune 1 + block 1 ffn prune 30% + recover` scored 0.8663 and cleared the 0.8657 floor. It measured 3,200.3/s on NumPy and 10,677.4/s on PyTorch. That is slower than the floor choice on both kernels.

The unrecovered combination repeated 0.8277 and still misses the floor. On PyTorch that row measured 11,364.4/s, faster than the floor choice, and the floor keeps it out of the choice.

## What stayed separate

The NumPy mixed-site note, the 400-step transformer report, and the earlier dual-kernel notes were not rewritten. This note is the dual-kernel measurement of the mixed-site rows.

## What this does not say

This host has no CUDA device. GPU timing is still unmeasured. Recovery stayed at 400 steps. This run combined only the block-0 head drop with the block-1 FFN prune.
