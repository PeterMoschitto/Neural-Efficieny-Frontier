# Transformer recovery after low-rank of the floor choice under PyTorch

The post-factor recovery note timed six rows in NumPy only. Both recovered factor rows still missed the 0.8657 floor, and that run kept `ffn prune 30% + recover`. This note asks whether that miss and that ranking hold when the same rows are timed under NumPy and PyTorch in one process.

## Setup

Rebuild the six pinned rows from [transformer-lowrank-choice-recovery.md](../specs/transformer-lowrank-choice-recovery.md). Time each under NumPy, then PyTorch, on CPU float64 with one thread. Spec: [transformer-lowrank-choice-recovery-runtime.md](../specs/transformer-lowrank-choice-recovery-runtime.md). Measured note: [transformer-lowrank-choice-recovery-runtime.md](../report/transformer-lowrank-choice-recovery-runtime.md).

## Result

Accuracies matched the NumPy-only note within 0.0001. Both recovered factor rows still miss the floor. Both runtimes pick `ffn prune 30% + recover`. The recovered 0.25 row was faster than the float choice on both kernels and still missed, so speed does not change the choice. The published transformer table is unchanged.
