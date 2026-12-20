# The block-1 head and block-0 FFN rows under PyTorch

The NumPy mixed-site run missed the floor after 400 recovery steps and chose `ffn prune 30% + recover`. That miss and that ranking had not been timed under a second kernel. This note is the re-time of the same six rows.

The specification is [docs/specs/transformer-block1-head-block0-ffn-runtime.md](../specs/transformer-block1-head-block0-ffn-runtime.md). The table is [the mixed-site PyTorch-runtime report](../report/transformer-block1-head-block0-ffn-runtime.md).

## What survived

Accuracy matched NumPy within 1e-12 on all six rows, and each NumPy accuracy matched the published mixed-site note within 0.0001.

Both runtimes choose **ffn prune 30% + recover**. Accuracy is 0.8688. NumPy measured 3,693.0 examples per second. PyTorch measured 10,929.2.

In the same run, `block 1 head prune 1 + block 0 ffn prune 30% + recover` scored 0.8642 and still missed the 0.8657 floor. It measured 3,310.3/s on NumPy and 11,026.9/s on PyTorch. On PyTorch that miss is faster than the chosen row. The floor keeps it out of the choice on both kernels.

The unrecovered combination repeated 0.8326 and still misses the floor. On PyTorch that row measured 10,605.4/s.

## What stayed separate

The NumPy mixed-site note, the 400-step transformer report, and the earlier dual-kernel notes were not rewritten. This note is the dual-kernel measurement of the remaining mixed-site rows.

## What this does not say

This host has no CUDA device. GPU timing is still unmeasured. Recovery stayed at 400 steps. This run combined only the block-1 head drop with the block-0 FFN prune.
