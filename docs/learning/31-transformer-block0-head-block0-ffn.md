# Combining the block-0 head drop with the block-0 FFN cut

Pruning 30% of the block-0 FFN scored 0.8529 and recovered to 0.8691 after 400 steps. Dropping one head in block 0 recovered to 0.8644 and missed the 0.8657 floor. This note times those two cuts on the same block.

The specification is [docs/specs/transformer-block0-head-block0-ffn.md](../specs/transformer-block0-head-block0-ffn.md). The numbers are [the block-0 same-block report](../report/transformer-block0-head-block0-ffn.md).

## What the combination did

`block 0 head prune 1 + block 0 ffn prune 30%` scored 0.8079 at 3,372.6 examples per second. That misses the floor. Either cut alone was already below the floor before recovery, and putting both on block 0 dropped accuracy further.

After 400 Adam steps the combined row scored 0.8648 at 3,318.5 examples per second. That still misses 0.8657. The recovered row is 0.0004 above the recovered head drop alone, and 0.0043 below the recovered block-0 FFN cut.

In the same run, `block 0 ffn prune 30%` repeated 0.8529 at 3,292.8/s, and `block 0 head prune 1 + recover` repeated 0.8644. `ffn prune 30% + recover` scored 0.8688 at 3,740.3/s.

## Choice

For this run, the fastest row at or above 0.8657 is **ffn prune 30% + recover**.

The 400-step transformer report still chooses that same row. The sensitivity labels, the 800-step notes, the mixed-site notes, and the block-1 same-block notes were not rewritten. The recovery budget stayed at 400 steps.

## What this does not say

The 800-step recovery of this miss is [35-transformer-combination-longer-recovery.md](35-transformer-combination-longer-recovery.md). That row clears the floor and stays slower than `ffn prune 30% + recover`. The dual-kernel re-time of the 400-step rows is [32-transformer-block0-head-block0-ffn-runtime.md](32-transformer-block0-head-block0-ffn-runtime.md). GPU timing is still unmeasured on this host.
