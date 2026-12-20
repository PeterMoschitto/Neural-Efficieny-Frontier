# Longer recovery of the two combination misses

After 400 Adam steps, two combination rows stayed under the 0.8657 floor. The block-0 same-block row scored 0.8648. The remaining mixed-site row scored 0.8642. Both misses held on the dual-kernel re-times. This note asks whether 800 recovery steps can clear the floor.

The specification is [docs/specs/transformer-combination-longer-recovery.md](../specs/transformer-combination-longer-recovery.md). The numbers are [the combination longer-recovery report](../report/transformer-combination-longer-recovery.md).

## What 800 steps did

`block 0 head prune 1 + block 0 ffn prune 30% + recover` repeated 0.8648 at 3,279.4 examples per second.

`block 0 head prune 1 + block 0 ffn prune 30% + recover 800` scored 0.8731 at 3,248.1 examples per second. That clears the floor. It is slower than `ffn prune 30% + recover`, which measured 3,751.1/s in the same run at accuracy 0.8688.

`block 1 head prune 1 + block 0 ffn prune 30% + recover` repeated 0.8642 at 3,339.1 examples per second.

`block 1 head prune 1 + block 0 ffn prune 30% + recover 800` scored 0.8738 at 3,319.9 examples per second. That clears the floor. It is slower than `ffn prune 30% + recover` in the same run.

## Choice

For this run, the fastest row at or above 0.8657 is **ffn prune 30% + recover**.

The 400-step transformer report still chooses that same row. The 400-step combination tables still record the misses at 0.8648 and 0.8642. Those tables were not rewritten.

## What this does not say

The budget stopped at 800. This run recovered only the two combination rows that missed the floor after 400 steps. The dual-kernel re-time is [36-transformer-combination-longer-recovery-runtime.md](36-transformer-combination-longer-recovery-runtime.md). Both runtimes keep the clear and still choose `ffn prune 30% + recover`. GPU timing is still unmeasured on this host.
