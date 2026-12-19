# Head prune together with FFN prune

Head prune alone cuts attention FLOPs. One dropped head plus 400 recovery steps stopped at 0.8626, just under the 0.8657 floor, and throughput stayed near the baseline. FFN prune 30% plus the same recovery is the choice under the floor. This note asks what happens when both shrinks are applied to the same frozen transformer.

The specification is [docs/specs/transformer-head-ffn-prune.md](../specs/transformer-head-ffn-prune.md). The numbers are in [the transformer report](../report/transformer.md). Scores for heads and for FFN units are both taken from the baseline. Recovery stays 400 Adam steps.

## What the combination did

Dropping one head and pruning 30% of the FFN cuts FLOPs from 2,477,824 to 1,831,552. After recovery the net scored 0.8626, the same accuracy as head prune alone, and measured 3,852.4 examples per second. That is faster than **ffn prune 30% + recover** at 3,746.5, and it is still under the floor.

Dropping two heads and pruning 30% of the FFN recovers only to 0.8423, below head prune 2 plus recovery at 0.8466. The extra FFN shrink did not buy back the lost heads on this recovery budget.

## Choice

The floor was not lowered. **ffn prune 30% + recover** remains the fastest row at or above 0.8657, accuracy 0.8688, throughput 3,746.5 examples per second.

## What this does not say

The transformer PyTorch-runtime note now times this same grid, including the combination rows. Both runtimes still choose FFN prune 30% plus recovery on the 400-step budget. The 800-step follow-on is [21-transformer-longer-recovery.md](21-transformer-longer-recovery.md). GPU timing is still unmeasured on this host.
