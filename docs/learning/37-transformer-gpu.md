# Transformer GPU protocol

The transformer conversion grid was timed on CPU under NumPy and under float64 PyTorch. Both kernels chose `ffn prune 30% + recover` under the 0.8657 floor. This note asks the same question on a CUDA device, and adds the readings that only make sense on an accelerator: peak allocated VRAM, utilization, and energy per inference when NVML returns samples.

The specification is [docs/specs/transformer-gpu.md](../specs/transformer-gpu.md). The measured or status note is [docs/report/transformer-gpu.md](../report/transformer-gpu.md).

## What is timed

The published transformer conversion grid is unchanged. Weights still come from the NumPy checkpoint. On device the timed path is float32. Quality for the floor choice uses those GPU float32 predictions. The NumPy float64 re-score of the checkpoint is only the integrity check against the published 0.8744 baseline.

Latency uses CUDA events on a batch that is already resident on the device. Host-to-device copy is measured once and kept out of p50, p95, and throughput. Peak allocated bytes come from the PyTorch caching allocator after a reset. NVML, when present, samples utilization and power during the timed loop. When NVML is absent, those columns stay empty. Absence is recorded; it is not reported as zero.

## What this host showed

This cloud build has a CUDA-enabled PyTorch wheel and no CUDA device. `python -m nef.transformer.gpu --probe` reports `cuda_available=False` and NVML missing. The command writes the status note instead of inventing timings. Exit code 2. That is the honest result until the same command runs on a machine where `torch.cuda.is_available()` is true.

## What to look for on a real GPU

The question that survives from CPU is whether fewer FLOPs still mean lower latency once the matmul is a dense device kernel, whether scaled INT8's storage win becomes a speed win, and whether the floor choice stays `ffn prune 30% + recover`. The floor stays at 0.99 of the NumPy baseline. The choice is highest CUDA-event throughput among rows that clear that floor.

## What this does not say

Apple MPS is out of the first measured table. A new conversion grid is out. Energy without NVML power samples is out. The CPU transformer reports are not rewritten from a GPU run. The MLP GPU note remains a separate measurement.
