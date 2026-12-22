# Transformer low-rank of the floor choice

The published transformer grid chooses `ffn prune 30% + recover` under the 0.8657 floor. That grid already timed explicit FFN factors on the dense baseline and on a prune-20% net. This note asks whether explicit factors of the floor choice itself keep the floor, and whether the FLOP cut becomes a speed win on this NumPy run.

## Setup

Recover `ffn prune 30%` for 400 Adam steps, then replace each remaining FFN map with explicit thin SVD factors at fractions 0.5 and 0.25. No recovery after factoring. Spec: [transformer-lowrank-choice.md](../specs/transformer-lowrank-choice.md). Measured note: [transformer-lowrank-choice.md](../report/transformer-lowrank-choice.md).

## Result

`ffn prune 30% + recover` repeated 0.8688. Low-rank 0.5 scored 0.8614 and missed the floor. Low-rank 0.25 scored 0.8137 and missed. Both factored rows were faster than the same-run float choice (3729.3/s and 3659.2/s versus 3164.8/s). This run therefore keeps choosing the float recovered prune. The published transformer table is unchanged.

Factoring without a post-factor recovery cut accuracy below the floor even though FLOPs and latency moved. Earlier published rows that recover after factoring are a different experiment.
