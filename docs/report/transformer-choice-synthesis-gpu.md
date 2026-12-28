# Transformer choice synthesis on a CUDA device

This note is the status of the synthesis GPU protocol on a host without a usable CUDA device. It is not a measured timing table.

The specification is `docs/specs/transformer-choice-synthesis-gpu.md`. The command must not invent GPU latency, VRAM, utilization, or energy.

## Probe

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs.

- CUDA available: `False`
- Device count: `0`
- Device name: `None`
- Torch: `2.15.0+cu132`
- CUDA build: `13.2`
- NVML: `False` (NVML unavailable: NVML Shared Library Not Found)

## Results

No configuration was timed. Re-run `python -m nef.transformer.choice_synthesis_gpu --quality-floor 0.99 --publish docs/report` on a machine where `torch.cuda.is_available()` is true.

## Limitations

Energy and utilization are only claimed when NVML returns samples on a real device. This host did not open a CUDA context for the seven synthesis rows. The CPU synthesis note, the older transformer GPU note, and the MLP GPU note are separate measurements.
