# The block-0 head recovery rows under PyTorch

The 800-step NumPy run cleared the block-0 head miss and still chose `ffn prune 30% + recover`. That ranking had not been timed under a second kernel. This note is the re-time of the same four rows.

The specification is [docs/specs/transformer-block0-head-recovery-runtime.md](../specs/transformer-block0-head-recovery-runtime.md). The table is [the block-0 head recovery PyTorch-runtime report](../report/transformer-block0-head-recovery-runtime.md).

## What survived

Accuracy matched NumPy within 1e-12 on all four rows, and each NumPy accuracy matched the published block-0 head recovery note within 0.0001.

Both runtimes choose **ffn prune 30% + recover**. Accuracy is 0.8688. NumPy measured 3,760.5 examples per second. PyTorch measured 11,090.1.

In the same run, `block 0 head prune 1 + recover 800` scored 0.8716 and cleared the 0.8657 floor. It measured 2,849.5/s on NumPy and 10,056.3/s on PyTorch. That is slower than the floor choice on both kernels.

The 400-step block-0 row repeated 0.8644 and still misses the floor.

## What stayed separate

The NumPy block-0 head recovery note, the 400-step transformer report, and the earlier 800-step tables were not rewritten. This note is the dual-kernel measurement of the block-0 recovery rows.

## What this does not say

This host has no CUDA device. GPU timing is still unmeasured. The recovery budget stayed 800 steps. This run recovered only the block-0 head drop.
