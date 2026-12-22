# Transformer longer recovery after low-rank of the floor choice under PyTorch

The 800-step post-factor recovery note timed eight rows in NumPy only. Both 800-step factored rows cleared the 0.8657 floor, and that NumPy run chose the 800-step 0.25 row because it was slightly faster than the float choice. This note asks whether that clear and that ranking hold when the same rows are timed under NumPy and PyTorch in one process.

## Setup

Rebuild the eight pinned rows from [transformer-lowrank-choice-longer-recovery.md](../specs/transformer-lowrank-choice-longer-recovery.md). Time each under NumPy, then PyTorch, on CPU float64 with one thread. Spec: [transformer-lowrank-choice-longer-recovery-runtime.md](../specs/transformer-lowrank-choice-longer-recovery-runtime.md). Measured note: [transformer-lowrank-choice-longer-recovery-runtime.md](../report/transformer-lowrank-choice-longer-recovery-runtime.md).

## Result

Accuracies matched the NumPy-only note within 0.0001. Both 800-step rows still clear the floor. Both stay slower than `ffn prune 30% + recover` on both kernels, so both runtimes pick the float recovered prune. The NumPy-only speed win did not survive the re-time. The published transformer table is unchanged.
