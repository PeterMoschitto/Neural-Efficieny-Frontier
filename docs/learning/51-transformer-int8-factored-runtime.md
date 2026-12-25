# INT8 of factored rows under PyTorch

The INT8 factored note timed 14 rows in NumPy only. Both INT8 paths cleared the 0.8657 floor, and that run chose dequant INT8 of the 800-step 0.25 factored row at 0.8678 and 3,756.6 examples per second, ahead of the same-run float recovered prune by 11.4/s. This note asks whether that clear and that ranking hold when the same rows are timed under NumPy and PyTorch in one process.

## Setup

Rebuild the 14 pinned rows from [transformer-int8-factored.md](../specs/transformer-int8-factored.md). Time each under NumPy, then PyTorch, on CPU float64 with one thread. Spec: [transformer-int8-factored-runtime.md](../specs/transformer-int8-factored-runtime.md). Measured note: [transformer-int8-factored-runtime.md](../report/transformer-int8-factored-runtime.md).

## Result

Accuracies matched the NumPy-only note within 0.0001. Both INT8 paths of every factored net cleared the floor again.

The two runtimes chose different rows. NumPy picks **ffn low-rank 0.25 of ffn prune 30% + recover + recover 800** at 0.8683 and 3,779.6 examples per second. PyTorch picks **int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800** at 0.8678 and 11,664.2. Those two rows are 0.2/s apart on NumPy and 0.6/s apart on PyTorch. Both stayed faster than the same-run float reference `ffn prune 30% + recover` on both kernels: NumPy 3,747.1/s and PyTorch 11,025.9/s.

The NumPy-only note chose the dequant INT8 row. This re-time keeps that row faster than the float recovered prune on both kernels, and the NumPy choice of this 14-row table moves to the unre-quantized float factored row by 0.2/s.

Scaled INT8 of the 0.25 factored net stored 76,064 bytes and stayed slower than the float recovered prune on both kernels. The other quantized factored rows cleared the floor. Dequant INT8 of the 800-step 0.5 factored row was slower than the float recovered prune on NumPy and faster on PyTorch.

The published transformer table is unchanged.

## What this does not say

This is one CPU float64 run, batch 64, one thread. Scaled INT8 still multiplies float activations and does not claim an integer GEMM. GPU timing stays out of this note. The 0.2/s and 0.6/s gaps are one run of 100 iterations.
