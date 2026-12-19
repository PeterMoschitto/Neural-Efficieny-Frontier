# Combining the block-1 head drop with the block-1 FFN cut

Block 1 can lose 30% of its FFN and keep the 0.8657 floor with no recovery. Dropping one head in block 1 recovered to 0.8678 after 400 steps and cleared the floor. This note times those two cuts on the same block.

The specification is [docs/specs/transformer-block1-head-block1-ffn.md](../specs/transformer-block1-head-block1-ffn.md). The numbers are [the same-block report](../report/transformer-block1-head-block1-ffn.md).

## What the combination did

`block 1 head prune 1 + block 1 ffn prune 30%` scored 0.8542 at 3,286.3 examples per second. That misses the floor. The block-1 FFN cut alone scored 0.8744. Adding the head drop removed that margin.

After 400 Adam steps the combined row scored 0.8692 at 3,288.3 examples per second. That clears 0.8657. It is slower than `ffn prune 30% + recover`, which measured 3,761.6/s in the same run at accuracy 0.8688.

In the same run, `block 1 ffn prune 30%` repeated 0.8744 at 3,238.3/s, and `block 1 head prune 1 + recover` repeated 0.8678.

## Choice

For this run, the fastest row at or above 0.8657 is **ffn prune 30% + recover**.

The 400-step transformer report still chooses that same row. The sensitivity labels, the 800-step notes, and the block-0 mixed-site notes were not rewritten.

## What this does not say

Recovery stayed at 400 steps. The other mixed sites were not timed. The dual-kernel re-time is [30-transformer-block1-head-block1-ffn-runtime.md](30-transformer-block1-head-block1-ffn-runtime.md). GPU timing is still unmeasured on this host.
