# The 800-step rows under PyTorch

The 800-step NumPy run chose `head prune 1 + ffn prune 30% + recover 800`. That ranking had not been timed under a second kernel. This note is the re-time of the same six rows.

The specification is [docs/specs/transformer-longer-recovery-runtime.md](../specs/transformer-longer-recovery-runtime.md). The table is [the longer-recovery PyTorch-runtime report](../report/transformer-longer-recovery-runtime.md).

## What survived

Accuracy matched NumPy within 1e-12 on all six rows, and each NumPy accuracy matched the published longer-recovery note within 0.0001.

Both runtimes choose **head prune 1 + ffn prune 30% + recover 800**. Accuracy is 0.8678. NumPy measured 3,823.1 examples per second. PyTorch measured 12,874.7.

In the same run, `ffn prune 30% + recover` scored 0.8688 and measured 3,737.8/s on NumPy and 11,352.7/s on PyTorch. The 800-step combined row is faster than that reference on both kernels, and it clears the 0.8657 floor.

`head prune 1 + recover 800` scored 0.8714. It clears the floor and is slower than both of those rows on both kernels.

## What stayed separate

The 400-step transformer report and the 400-step dual-kernel note still choose **ffn prune 30% + recover**. Those tables were not rewritten. This note is the dual-kernel measurement of the 800-step rows.

## What this does not say

This host has no CUDA device. GPU timing is still unmeasured. The recovery budget stayed 800 steps.
