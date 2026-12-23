# INT8 of recovered single-site rows under PyTorch

The INT8 recovered single-site note timed 29 rows in NumPy only. Both INT8 paths cleared the 0.8657 floor, and that run kept `ffn prune 30% + recover` at 0.8688 and 3,756.4 examples per second. This note asks whether that clear and that ranking hold when the same rows are timed under NumPy and PyTorch in one process.

## Setup

Rebuild the 29 pinned rows from [transformer-int8-recovered-single-site.md](../specs/transformer-int8-recovered-single-site.md). Time each under NumPy, then PyTorch, on CPU float64 with one thread. Spec: [transformer-int8-recovered-single-site-runtime.md](../specs/transformer-int8-recovered-single-site-runtime.md). Measured note: [transformer-int8-recovered-single-site-runtime.md](../report/transformer-int8-recovered-single-site-runtime.md).

## Result

Accuracies matched the NumPy-only note within 0.0001. Both runtimes pick **ffn prune 30% + recover** at 0.8688. NumPy measured 3754.2 examples per second. PyTorch measured 11262.3.

Every quantized row cleared the floor and stayed slower than that float reference on both kernels. The fastest quantized NumPy row was `int8 of block 0 ffn prune 30% + recover` at 0.8689 and 3270.6/s. The fastest quantized PyTorch row was `int8 of head prune 1 + recover 800` at 0.8708 and 10557.8/s.

The published transformer table is unchanged.

## What this does not say

This is one CPU float64 run, batch 64, one thread. Scaled INT8 still multiplies float activations and does not claim an integer GEMM. INT8 of factored nets and GPU timing stay out of this note.
