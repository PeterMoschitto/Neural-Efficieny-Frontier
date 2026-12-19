# Combining the block-0 head drop with the block-1 FFN cut

Block 1 can lose 30% of its FFN and keep the 0.8657 floor with no recovery. Dropping one head in block 0 recovered to 0.8644 after 400 steps and missed the floor. This note times those two cuts on the same net.

The specification is [docs/specs/transformer-block0-head-block1-ffn.md](../specs/transformer-block0-head-block1-ffn.md). The numbers are [the mixed-site report](../report/transformer-block0-head-block1-ffn.md).

## What the combination did

`block 0 head prune 1 + block 1 ffn prune 30%` scored 0.8277 at 3,268.9 examples per second. That is close to the unrecovered block-0 head drop alone, which scored 0.8275 in the sensitivity run. The block-1 FFN cut did not carry the head drop over the floor.

After 400 Adam steps the combined row scored 0.8663 at 3,257.9 examples per second. That clears 0.8657. It is slower than `ffn prune 30% + recover`, which measured 3,727.3/s in the same run at accuracy 0.8688.

In the same run, `block 1 ffn prune 30%` repeated 0.8744 at 3,211.1/s, and `block 0 head prune 1 + recover` repeated 0.8644.

## Choice

For this run, the fastest row at or above 0.8657 is **ffn prune 30% + recover**.

The 400-step transformer report still chooses that same row. The sensitivity labels and the 800-step notes were not rewritten.

## What this does not say

Recovery stayed at 400 steps. The other mixed sites were not timed. The dual-kernel re-time is [28-transformer-block0-head-block1-ffn-runtime.md](28-transformer-block0-head-block1-ffn-runtime.md). GPU timing is still unmeasured on this host.
