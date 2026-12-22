# Transformer low-rank of the floor choice under PyTorch

The low-rank-of-choice note timed four rows in NumPy only. Both factor fractions missed the 0.8657 floor, and that run kept `ffn prune 30% + recover`. This note asks whether that miss and that ranking hold when the same rows are timed under NumPy and PyTorch in one process.

## Setup

Rebuild the four pinned rows from [transformer-lowrank-choice.md](../specs/transformer-lowrank-choice.md). Time each under NumPy, then PyTorch, on CPU float64 with one thread. Spec: [transformer-lowrank-choice-runtime.md](../specs/transformer-lowrank-choice-runtime.md). Measured note: [transformer-lowrank-choice-runtime.md](../report/transformer-lowrank-choice-runtime.md).

## Result

Accuracies matched the NumPy-only note within 0.0001. Both low-rank rows still miss the floor. Both runtimes pick `ffn prune 30% + recover`. On this dual-kernel host the factored rows were not faster than the float choice on both kernels, so the NumPy-only low-rank speed win did not survive the re-time. The published transformer table is unchanged.
