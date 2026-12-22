# Transformer recovery after low-rank of the floor choice

Explicit FFN factors of `ffn prune 30% + recover` missed the 0.8657 floor when no recovery ran after factoring. This note asks whether a second 400-step recovery on those factored nets brings either miss back over the floor.

## Setup

Recover `ffn prune 30%` for 400 Adam steps, factor at 0.5 and 0.25, then recover the factored parameters for another 400 steps. Spec: [transformer-lowrank-choice-recovery.md](../specs/transformer-lowrank-choice-recovery.md). Measured note: [transformer-lowrank-choice-recovery.md](../report/transformer-lowrank-choice-recovery.md).

## Result

`ffn prune 30% + recover` repeated 0.8688. Unrecovered factors repeated 0.8614 and 0.8137. The second recovery raised those scores to 0.8630 and 0.8639. Both still miss 0.8657, so this run keeps choosing the float recovered prune. The published transformer table is unchanged.

A longer second recovery is a different experiment and is out of this note.
