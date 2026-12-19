# The sensitivity labels under PyTorch

The one-site sensitivity note labeled each pair from NumPy accuracy. Those labels had not been checked under a second kernel. This note is the re-time of the same 17 rows.

The specification is [docs/specs/transformer-sensitivity-runtime.md](../specs/transformer-sensitivity-runtime.md). The table is [the sensitivity PyTorch-runtime report](../report/transformer-sensitivity-runtime.md).

## What survived

Accuracy matched NumPy within 1e-12 on all 17 rows, and each NumPy accuracy matched the published sensitivity note within 0.0001.

NumPy and PyTorch assign the same labels as that note:

- Block 1 FFN prune 10%, 20%, and 30% are high. At 30% the unrecovered row scored 0.8744.
- Block 0 FFN prune 10% is high. The 20% and 30% cuts are medium.
- Block 0 head prune 1 is low. Recovery stopped at 0.8644, under the 0.8657 floor.
- Block 1 head prune 1 is medium. Recovery reached 0.8678.

## What stayed separate

The NumPy sensitivity report, the 400-step transformer frontier, and the 800-step notes were not rewritten. This table does not choose a new frontier row.

## What this does not say

This host has no CUDA device. GPU timing is still unmeasured. The recovery budget stayed 400 steps. The 800-step recovery of the block-0 head miss is [25-transformer-block0-head-recovery.md](25-transformer-block0-head-recovery.md), re-timed under PyTorch in [26-transformer-block0-head-recovery-runtime.md](26-transformer-block0-head-recovery-runtime.md).
