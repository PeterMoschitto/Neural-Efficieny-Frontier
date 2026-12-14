# GPU protocol

Version 1 timed every conversion in NumPy. The CPU PyTorch path asked whether those speed rankings were a NumPy artifact. Both kernels picked prune 30% plus recovery, and scaled INT8 stayed slower than the float baseline. This note asks the same question on a CUDA device, and adds the readings that only make sense on an accelerator: peak allocated VRAM, utilization, and energy per inference when NVML returns samples.

The specification is [docs/specs/gpu-protocol.md](../specs/gpu-protocol.md). The measured or status note is [docs/report/gpu-protocol.md](../report/gpu-protocol.md).

## What is timed

The version-1 conversion grid is unchanged. Weights still come from the NumPy checkpoint. On device the timed path is float32. Quality for the floor choice uses those GPU float32 predictions. The NumPy float64 re-score of the checkpoint is only the integrity check against the published 0.8827 baseline.

Latency uses CUDA events on a batch that is already resident on the device. Host-to-device copy is measured once and kept out of p50, p95, and throughput. Peak allocated bytes come from the PyTorch caching allocator after a reset. NVML, when present, samples utilization and power during the timed loop. Energy per example is mean power times the timed window, divided by the timed examples. When NVML is absent, those columns stay empty. Absence is recorded; it is not reported as zero.

## What this host showed

This cloud build has a CUDA-enabled PyTorch wheel and no CUDA device. `python -m nef.gpu --probe` reports `cuda_available=False` and NVML missing. The command writes the status note instead of inventing timings. Exit code 2. That is the honest result until the same command runs on a machine where `torch.cuda.is_available()` is true.

## What to look for on a real GPU

The question that survives from CPU is whether fewer FLOPs still mean lower latency once the matmul is a dense device kernel, and whether scaled INT8's storage win becomes a speed win. The floor stays at 0.99 of the NumPy baseline. The choice is highest CUDA-event throughput among rows that clear that floor.

## What this does not say

Apple MPS is out of the first measured table. A new conversion grid is out. Energy without NVML power samples is out. The version-1 report is not rewritten from a GPU run.
