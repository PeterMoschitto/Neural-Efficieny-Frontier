# Transformer choice synthesis on a CUDA device

The CPU synthesis run named the transformer choice `int8 of head prune 1 + ffn prune 30% + recover 800`. The older transformer GPU protocol times the published 400-step grid, which does not include that row. This note asks the same floor question for the seven synthesis rows on a CUDA device, and adds peak allocated VRAM, utilization, and energy per inference when NVML returns samples.

The specification is [docs/specs/transformer-choice-synthesis-gpu.md](../specs/transformer-choice-synthesis-gpu.md). The status note is [docs/report/transformer-choice-synthesis-gpu.md](../report/transformer-choice-synthesis-gpu.md).

## What is timed

The seven rows are the synthesis rows. Weights still come from the NumPy checkpoint. Dequant INT8 expands the recovered weights to float and then runs the float32 forward. On device the timed path is float32. Quality for the floor choice uses those GPU float32 predictions. The NumPy float64 re-score of the checkpoint is only the integrity check against the published 0.8744 baseline.

Latency uses CUDA events on a batch that is already resident on the device. Host-to-device copy is measured once and kept out of p50, p95, and throughput. Peak allocated bytes come from the PyTorch caching allocator after a reset. NVML, when present, samples utilization and power during the timed loop. When NVML is absent, those columns stay empty.

## What this host showed

This cloud build has a CUDA-enabled PyTorch wheel and no CUDA device. `python -m nef.transformer.choice_synthesis_gpu --probe` reports `cuda_available=False` and NVML missing. The command writes the status note instead of inventing timings. Exit code 2. That is the honest result until the same command runs on a machine where `torch.cuda.is_available()` is true.

## What to look for on a real GPU

The question is whether the CPU synthesis choice still wins once the matmul is a dense device kernel, and whether fewer FLOPs still mean lower latency. The floor stays at 0.99 of the NumPy baseline. The choice is highest CUDA-event throughput among the seven rows that clear that floor.

## What this does not say

Apple MPS is out of the first measured table. Scaled INT8 is out of this run. Energy without NVML power samples is out. The CPU synthesis note and the published transformer tables are not rewritten from a GPU run. The MLP GPU note and the older transformer GPU note remain separate measurements.
