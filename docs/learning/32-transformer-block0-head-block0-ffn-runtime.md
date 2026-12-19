# The block-0 same-block rows under PyTorch

The NumPy block-0 same-block run missed the floor after 400 recovery steps and chose `ffn prune 30% + recover`. That miss and that ranking had not been timed under a second kernel. This note is the re-time of the same six rows.

The specification is [docs/specs/transformer-block0-head-block0-ffn-runtime.md](../specs/transformer-block0-head-block0-ffn-runtime.md). The table is [the block-0 same-block PyTorch-runtime report](../report/transformer-block0-head-block0-ffn-runtime.md).

## What survived

Accuracy matched NumPy within 1e-12 on all six rows, and each NumPy accuracy matched the published block-0 same-block note within 0.0001.

Both runtimes choose **ffn prune 30% + recover**. Accuracy is 0.8688. NumPy measured 3,775.7 examples per second. PyTorch measured 11,228.2.

In the same run, `block 0 head prune 1 + block 0 ffn prune 30% + recover` scored 0.8648 and still missed the 0.8657 floor. It measured 3,335.2/s on NumPy and 11,209.3/s on PyTorch. The floor keeps it out of the choice on both kernels.

The unrecovered combination repeated 0.8079 and still misses the floor. On PyTorch that row measured 11,074.5/s.

## What stayed separate

The NumPy block-0 same-block note, the 400-step transformer report, and the earlier dual-kernel notes were not rewritten. This note is the dual-kernel measurement of the block-0 same-block rows.

## What this does not say

This host has no CUDA device. GPU timing is still unmeasured. Recovery stayed at 400 steps. This run combined only the block-0 head drop with the block-0 FFN prune.
