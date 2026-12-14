# The same conversions under PyTorch

Version 1 timed every conversion in NumPy. The choice under the floor was prune 30% plus 400 recovery steps. Scaled INT8 stored fewer bytes and was slower than the float baseline. Those were measurements of one matmul. This note asks whether they survive a second one.

The specification is [docs/specs/pytorch-runtime.md](../specs/pytorch-runtime.md). The numbers are [the PyTorch-runtime report](../report/pytorch-runtime.md). NumPy and PyTorch were timed in one process, on CPU, one thread each, float64. Accuracy agreed within 1e-12 on every row. The floor stayed at 0.8739.

## What survived

Both runtimes pick **prune 30% + recover**. NumPy measured 345846.8 examples per second. PyTorch measured 486165.4. Absolute rates differ. The ranking under the floor does not. The version-1 speed winner is not a NumPy-only artifact on this machine.

Scaled INT8 stayed slower than the baseline on both sides. NumPy: 232433 against 263007. PyTorch: 302433 against 348729. Fewer stored bytes still do not mean a faster product when the FLOP count is unchanged and the path applies a scale after the multiply.

Quarter-rank remains the fastest row under both kernels and remains under the floor. Quality conclusions from version 1 are unchanged, because accuracy is the same number on both runtimes.

## What changed

PyTorch was faster than NumPy on every row in this run. That is a property of the two libraries on this CPU, not a reason to rewrite the conversion grid. Rows that share the same shapes can still land a few percent apart in throughput on a single 100-iteration sample. The gap from the chosen row to the next floor-clearing row is larger than that noise on both runtimes.

## What this does not say

CUDA was available in the installed wheel and was not used. Energy was not measured. Layer sensitivity is a different grid. The GPU protocol is the follow-on that needs a machine with a real device; see [16-gpu-protocol.md](16-gpu-protocol.md).
