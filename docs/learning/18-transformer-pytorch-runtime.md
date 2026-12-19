# The transformer conversions under PyTorch

The patch transformer grid was timed in NumPy. The choice under the floor was FFN prune 30% plus 400 recovery steps. Scaled INT8 stored fewer bytes and was slower than the float baseline. Explicit FFN factors cut FLOPs and barely moved NumPy latency. One-head prune missed the floor after recovery. Combining that head drop with FFN prune 30% was faster after recovery and still missed the floor. Those were measurements of one runtime. This note asks whether they survive a second one.

The current specification is [docs/specs/transformer-pytorch-combined-grid.md](../specs/transformer-pytorch-combined-grid.md). The first dual-kernel protocol is [docs/specs/transformer-pytorch-runtime.md](../specs/transformer-pytorch-runtime.md). The numbers are [the transformer PyTorch-runtime report](../report/transformer-pytorch-runtime.md). NumPy and PyTorch were timed in one process, on CPU, one thread each, float64. Accuracy agreed within 1e-12 on every row. The floor stayed at 0.8657.

## What survived

Both runtimes pick **ffn prune 30% + recover**. NumPy measured 3751.3 examples per second. PyTorch measured 11088.7. Absolute rates differ. The ranking under the floor does not. The transformer speed winner is not a NumPy-only artifact on this machine.

Scaled INT8 stayed slower than the baseline on both sides. NumPy: 2779.5 against 2880.8. PyTorch: 8957.0 against 9906.1. Fewer stored bytes still do not mean a faster product when the FLOP count is unchanged and the path applies a scale after the multiply.

Head prune 1 + recover scored 0.8626 on both runtimes, under the 0.8657 floor. Head prune 1 + ffn prune 30% + recover scored the same 0.8626. Quality conclusions from the NumPy transformer note are unchanged, because accuracy is the same number on both runtimes.

## What changed

PyTorch was faster than NumPy on every row in this run. That is a property of the two libraries on this CPU, not a reason to rewrite the conversion grid.

The combination rows are faster than the floor choice on both kernels, and they stay under the floor. After recovery, dropping one head and pruning 30% of the FFN measured 3856.2 examples per second on NumPy and 13090.4 on PyTorch. The recovered accuracy is 0.8626.

The fastest PyTorch row is head prune 2 + ffn prune 30%, at 15225.0 examples per second, accuracy 0.5174. On NumPy that same row measured 4154.3. Neither accuracy clears 0.8657, so the row does not become the choice.

Explicit half-rank FFN factors stayed near the baseline on NumPy (2873.1 against 2880.8) and a little above it on PyTorch (9813.2 against 9906.1). They still trail FFN prune under the floor on both kernels.

## What this does not say

CUDA was available in the installed wheel and was not used. Energy was not measured. GPU timing of the transformer still needs a machine with a real device. A longer recovery is a different experiment.
