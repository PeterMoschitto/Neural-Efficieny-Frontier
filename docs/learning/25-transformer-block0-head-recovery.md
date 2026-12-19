# Longer recovery of the block-0 head miss

After 400 Adam steps, dropping one head in block 0 scored 0.8644. The floor is 0.8657. The dual-kernel re-time kept that low label. This note asks whether 800 recovery steps can clear the floor.

The specification is [docs/specs/transformer-block0-head-recovery.md](../specs/transformer-block0-head-recovery.md). The numbers are [the block-0 head recovery report](../report/transformer-block0-head-recovery.md).

## What 800 steps did

`block 0 head prune 1 + recover` repeated 0.8644 at 2,922.8 examples per second.

`block 0 head prune 1 + recover 800` scored 0.8716 at 2,877.7 examples per second. That clears the floor. It is slower than `ffn prune 30% + recover`, which measured 3,773.2/s in the same run at accuracy 0.8688.

## Choice

For this run, the fastest row at or above 0.8657 is **ffn prune 30% + recover**.

The 400-step transformer report still chooses that same row. The earlier 800-step table, which recovered both blocks together, still chooses `head prune 1 + ffn prune 30% + recover 800`. Those tables were not rewritten.

## What this does not say

The budget stopped at 800. This run recovered only the block-0 head drop. The dual-kernel re-time is [26-transformer-block0-head-recovery-runtime.md](26-transformer-block0-head-recovery-runtime.md). Both runtimes pick `ffn prune 30% + recover`. GPU timing is still unmeasured on this host.
