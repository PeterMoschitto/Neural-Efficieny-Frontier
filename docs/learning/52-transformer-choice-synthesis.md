# Transformer choice synthesis

Later notes measured transformer rows that cleared the 0.8657 floor and beat `ffn prune 30% + recover` on both kernels. Those notes kept the published table unchanged, so the lab still had no single transformer choice. This note times the published choice and those rows in one process.

## Setup

Rebuild the seven pinned rows from [transformer-choice-synthesis.md](../specs/transformer-choice-synthesis.md). Time each under NumPy, then PyTorch, on CPU float64 with one thread. Measured note: [transformer-choice-synthesis.md](../report/transformer-choice-synthesis.md).

## Result

Accuracies matched the published notes within 0.0001.

Both runtimes pick **int8 of head prune 1 + ffn prune 30% + recover 800**, accuracy 0.8685. NumPy measured 3,844.0 examples per second. PyTorch measured 12,970.5. The same-run float reference `ffn prune 30% + recover` measured 3,745.3/s on NumPy and 11,118.8/s on PyTorch.

The float 800-step combined row, the 800-step 0.25 factored row, and dequant INT8 of that factored row also cleared the floor and stayed faster than the float reference on both kernels. They stayed slower than the chosen row on both kernels.

Dequant INT8 of the float reference scored 0.8691. NumPy measured 3,344.1/s, slower than the float reference. PyTorch measured 11,236.4/s, faster than the float reference. The earlier four-row INT8 re-time had that row faster on both kernels. This run does not repeat the NumPy half of that win.

The published transformer table keeps its 400-step choice.

## What this does not say

This is one CPU float64 run, batch 64, one thread. GPU timing stays out of this note. The published tables remain the record of their own runs.
