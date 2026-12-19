# Longer recovery on two transformer near misses

After 400 Adam steps, dropping one head, and dropping that head plus 30% of the FFN, both scored 0.8626. The floor is 0.8657. The combined row was already faster than the floor choice. This note asks whether 800 recovery steps can clear the floor.

The specification is [docs/specs/transformer-longer-recovery.md](../specs/transformer-longer-recovery.md). The numbers are [the longer-recovery report](../report/transformer-longer-recovery.md). The published 400-step grid is unchanged.

## What 800 steps did

`head prune 1 + recover 800` scored 0.8714 at 2,909.9 examples per second. That clears the floor. It is slower than `ffn prune 30% + recover`, which measured 3,755.4/s in the same run at accuracy 0.8688.

`head prune 1 + ffn prune 30% + recover 800` scored 0.8678 at 3,864.4 examples per second. That also clears the floor, and it is faster than the 400-step reference in this run.

The 400-step rows in this same run repeated the earlier scores: 0.8626 for both near misses.

## Choice

For this 800-step experiment, the fastest row at or above 0.8657 is **head prune 1 + ffn prune 30% + recover 800**.

The 400-step transformer report still chooses **ffn prune 30% + recover**. That grid was not rewritten. The dual-kernel re-time of these 800-step rows is [22-transformer-longer-recovery-runtime.md](22-transformer-longer-recovery-runtime.md). Both runtimes choose the same 800-step combined row.

## What this does not say

The budget stopped at 800. GPU timing is still unmeasured on this host.
