# INT8 of recovered head and FFN combinations under PyTorch

The INT8 recovered-combination note timed 17 rows in NumPy only. Every quantized combination cleared the 0.8657 floor, and that run chose `int8 of head prune 1 + ffn prune 30% + recover 800` at 0.8685 and 3831.0 examples per second. This note asks whether that clear and that ranking hold when the same rows are timed under NumPy and PyTorch in one process.

## Setup

Rebuild the 17 pinned rows from [transformer-int8-recovered-combinations.md](../specs/transformer-int8-recovered-combinations.md). Time each under NumPy, then PyTorch, on CPU float64 with one thread. Spec: [transformer-int8-recovered-combinations-runtime.md](../specs/transformer-int8-recovered-combinations-runtime.md). Measured note: [transformer-int8-recovered-combinations-runtime.md](../report/transformer-int8-recovered-combinations-runtime.md).

## Result

Accuracies matched the NumPy-only note within 0.0001. Both runtimes pick **int8 of head prune 1 + ffn prune 30% + recover 800** at 0.8685. NumPy measured 3855.6 examples per second. PyTorch measured 12867.9. That row is faster than the same-run float reference `ffn prune 30% + recover` on both kernels.

Scaled INT8 of the same recovered net scored 0.8685 and stored 78496 bytes. NumPy measured 3707.1, slower than the float reference at 3761.1. PyTorch measured 11747.5, faster than the float reference at 11360.4. The kernels disagree on that comparison, and both still pick the dequant row.

The other quantized combinations clear the floor and stay slower than the float recovered prune on both kernels. The published transformer table is unchanged.

## What this does not say

This is one CPU float64 run, batch 64, one thread. Scaled INT8 still multiplies float activations and does not claim an integer GEMM. INT8 of factored nets, INT8 of single-site recovered rows, and GPU timing stay out of this note.
