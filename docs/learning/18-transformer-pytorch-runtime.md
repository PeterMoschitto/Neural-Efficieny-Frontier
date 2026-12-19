# The transformer conversions under PyTorch

The patch transformer grid was timed in NumPy. The choice under the floor was FFN prune 30% plus 400 recovery steps. Scaled INT8 stored fewer bytes and was slower than the float baseline. Explicit FFN factors cut FLOPs and barely moved NumPy latency. One-head prune missed the floor after recovery. Those were measurements of one runtime. This note asks whether they survive a second one.

The specification is [docs/specs/transformer-pytorch-runtime.md](../specs/transformer-pytorch-runtime.md). The numbers are [the transformer PyTorch-runtime report](../report/transformer-pytorch-runtime.md). NumPy and PyTorch were timed in one process, on CPU, one thread each, float64. Accuracy agreed within 1e-12 on every row. The floor stayed at 0.8657.

## What survived

Both runtimes pick **ffn prune 30% + recover**. NumPy measured 3771.2 examples per second. PyTorch measured 11306.9. Absolute rates differ. The ranking under the floor does not. The transformer speed winner is not a NumPy-only artifact on this machine.

Scaled INT8 stayed slower than the baseline on both sides. NumPy: 2823.1 against 2865.0. PyTorch: 9256.5 against 9379.4. Fewer stored bytes still do not mean a faster product when the FLOP count is unchanged and the path applies a scale after the multiply.

Head prune 1 + recover scored 0.8626 on both runtimes, under the 0.8657 floor. Quality conclusions from the NumPy transformer note are unchanged, because accuracy is the same number on both runtimes.

## What changed

PyTorch was faster than NumPy on every row in this run. That is a property of the two libraries on this CPU, not a reason to rewrite the conversion grid.

Head prune moved more on PyTorch than on NumPy. Dropping two heads and recovering measured 12650.3 examples per second on PyTorch, the fastest row in that table, and 3001.4 on NumPy. The recovered accuracy is 0.8466, so the row stays under the floor and does not become the choice. On NumPy the same row was not even the fastest miss.

Explicit half-rank FFN factors stayed near the baseline on NumPy (2875.6 against 2865.0) and a little above it on PyTorch (9674.9 against 9379.4). They still trail FFN prune under the floor on both kernels.

## What this does not say

CUDA was available in the installed wheel and was not used. Energy was not measured. Combining head prune with FFN prune is a different grid. GPU timing of the transformer still needs a machine with a real device.
