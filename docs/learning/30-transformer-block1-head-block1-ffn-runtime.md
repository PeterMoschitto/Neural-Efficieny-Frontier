# The same-block rows under PyTorch

The NumPy same-block run cleared the recovered combination and still chose `ffn prune 30% + recover`. That ranking had not been timed under a second kernel. This note is the re-time of the same six rows.

The specification is [docs/specs/transformer-block1-head-block1-ffn-runtime.md](../specs/transformer-block1-head-block1-ffn-runtime.md). The table is [the same-block PyTorch-runtime report](../report/transformer-block1-head-block1-ffn-runtime.md).

## What survived

Accuracy matched NumPy within 1e-12 on all six rows, and each NumPy accuracy matched the published same-block note within 0.0001.

Both runtimes choose **ffn prune 30% + recover**. Accuracy is 0.8688. NumPy measured 3,739.9 examples per second. PyTorch measured 10,991.7.

In the same run, `block 1 head prune 1 + block 1 ffn prune 30% + recover` scored 0.8692 and cleared the 0.8657 floor. It measured 3,272.9/s on NumPy and 10,613.1/s on PyTorch. That is slower than the floor choice on both kernels.

The unrecovered combination repeated 0.8542 and still misses the floor. On PyTorch that row measured 10,836.4/s, and the floor keeps it out of the choice.

## What stayed separate

The NumPy same-block note, the 400-step transformer report, and the earlier dual-kernel notes were not rewritten. This note is the dual-kernel measurement of the same-block rows.

## What this does not say

This host has no CUDA device. GPU timing is still unmeasured. Recovery stayed at 400 steps. This run combined only the block-1 head drop with the block-1 FFN prune.
