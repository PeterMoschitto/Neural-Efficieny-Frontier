# Which transformer site can shrink

The published transformer grid prunes both FFN blocks together, and it drops the same head count in both blocks. Under the 0.8657 floor that grid chose `ffn prune 30% + recover`. This measurement changes one site and leaves the other block as it was in the frozen checkpoint.

The specification is [docs/specs/transformer-sensitivity.md](../specs/transformer-sensitivity.md). The numbers are [the transformer-sensitivity report](../report/transformer-sensitivity.md).

## What the split showed

Block 1 is the tolerant FFN. Pruning 10%, 20%, or 30% of that block alone cleared 0.8657 with no recovery. At 30% the unrecovered row scored 0.8744, matching the baseline, at 3,244.5 examples per second.

Block 0 is the sensitive FFN. A 10% cut stayed above the floor. A 20% cut scored 0.8640 and needed recovery. A 30% cut scored 0.8529 and recovered to 0.8691. The published both-blocks `ffn prune 30%` row scored 0.8547 before recovery, close to the block 0 cut alone.

Heads follow the same direction, with a tighter margin. One dropped head in block 1 recovered to 0.8678. One dropped head in block 0 recovered to 0.8644 and stayed under the floor. The published both-blocks `head prune 1 + recover` scored 0.8626. The 800-step recovery of that block-0 miss is [25-transformer-block0-head-recovery.md](25-transformer-block0-head-recovery.md), re-timed under PyTorch in [26-transformer-block0-head-recovery-runtime.md](26-transformer-block0-head-recovery-runtime.md). The mixed cut with the block-1 FFN is [27-transformer-block0-head-block1-ffn.md](27-transformer-block0-head-block1-ffn.md), re-timed under PyTorch in [28-transformer-block0-head-block1-ffn-runtime.md](28-transformer-block0-head-block1-ffn-runtime.md). The same-block cut of a block-1 head drop and a block-1 FFN prune is [29-transformer-block1-head-block1-ffn.md](29-transformer-block1-head-block1-ffn.md), re-timed under PyTorch in [30-transformer-block1-head-block1-ffn-runtime.md](30-transformer-block1-head-block1-ffn-runtime.md). The same-block cut of a block-0 head drop and a block-0 FFN prune is [31-transformer-block0-head-block0-ffn.md](31-transformer-block0-head-block0-ffn.md), re-timed under PyTorch in [32-transformer-block0-head-block0-ffn-runtime.md](32-transformer-block0-head-block0-ffn-runtime.md). The remaining mixed cut, a block-1 head drop with a block-0 FFN prune, is [33-transformer-block1-head-block0-ffn.md](33-transformer-block1-head-block0-ffn.md), re-timed under PyTorch in [34-transformer-block1-head-block0-ffn-runtime.md](34-transformer-block1-head-block0-ffn-runtime.md). The 800-step recovery of the two combination misses is [35-transformer-combination-longer-recovery.md](35-transformer-combination-longer-recovery.md), re-timed under PyTorch in [36-transformer-combination-longer-recovery-runtime.md](36-transformer-combination-longer-recovery-runtime.md).

## What this does not change

A one-site row that clears the floor is not a new frontier choice. `block 1 ffn prune 30%` is slower than the published both-blocks choice. The 400-step transformer table and the 800-step notes are unchanged. Recovery stayed at 400 steps. The dual-kernel re-time is [24-transformer-sensitivity-runtime.md](24-transformer-sensitivity-runtime.md). Both runtimes assign the same labels. GPU timing is still unmeasured on this host.
