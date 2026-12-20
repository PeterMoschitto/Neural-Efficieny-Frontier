# Combining the block-1 head drop with the block-0 FFN cut

Pruning 30% of the block-0 FFN scored 0.8529 and recovered to 0.8691 after 400 steps. Dropping one head in block 1 recovered to 0.8678 and cleared the 0.8657 floor. This note times those two cuts on the same net.

The specification is [docs/specs/transformer-block1-head-block0-ffn.md](../specs/transformer-block1-head-block0-ffn.md). The numbers are [the remaining mixed-site report](../report/transformer-block1-head-block0-ffn.md).

## What the combination did

`block 1 head prune 1 + block 0 ffn prune 30%` scored 0.8326 at 3,316.7 examples per second. That misses the floor. The unrecovered row is below the recovered block-1 head drop alone, and below the floor.

After 400 Adam steps the combined row scored 0.8642 at 3,320.2 examples per second. That still misses 0.8657. The recovered row is 0.0036 below the recovered block-1 head drop alone, and 0.0049 below the recovered block-0 FFN cut.

In the same run, `block 0 ffn prune 30%` repeated 0.8529 at 3,276.2/s, and `block 1 head prune 1 + recover` repeated 0.8678. `ffn prune 30% + recover` scored 0.8688 at 3,666.7/s.

## Choice

For this run, the fastest row at or above 0.8657 is **ffn prune 30% + recover**.

The 400-step transformer report still chooses that same row. The sensitivity labels, the 800-step notes, the earlier mixed-site notes, and the same-block notes were not rewritten. The recovery budget stayed at 400 steps.

## What this does not say

The 800-step recovery of this miss is [35-transformer-combination-longer-recovery.md](35-transformer-combination-longer-recovery.md). That row clears the floor and stays slower than `ffn prune 30% + recover`. The dual-kernel re-time of the 400-step rows is [34-transformer-block1-head-block0-ffn-runtime.md](34-transformer-block1-head-block0-ffn-runtime.md). Both runtimes keep the miss and still choose `ffn prune 30% + recover`. GPU timing is still unmeasured on this host.
