# Transformer longer recovery after low-rank of the floor choice

After a second 400-step recovery, both factored floor-choice rows still missed the 0.8657 floor: 0.8630 at 0.5 and 0.8639 at 0.25. This note asks whether 800 recovery steps after factoring can bring either miss back over the floor.

## Setup

Keep the first recovery at 400 steps. Factor the recovered prune-30% net. Recover each factored net for 400 steps as a reference, and for 800 steps from the same factored weights. Spec: [transformer-lowrank-choice-longer-recovery.md](../specs/transformer-lowrank-choice-longer-recovery.md). Measured note: [transformer-lowrank-choice-longer-recovery.md](../report/transformer-lowrank-choice-longer-recovery.md).

## Result

Both 800-step rows clear the floor. Low-rank 0.5 scored 0.8743 and stayed slower than `ffn prune 30% + recover`. Low-rank 0.25 scored 0.8683 at 3747.7 examples per second, faster than the float choice at 3727.2 in this NumPy run, so this run chooses the 800-step 0.25 row. The published transformer table is unchanged. A dual-kernel re-time is the next check, because throughput a few tenths of a percent apart can swap on a repeat.
