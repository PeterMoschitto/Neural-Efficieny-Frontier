# GPU protocol, specification

This file is pinned before the run. Version 1 and the PyTorch CPU path timed every conversion on the host CPU. This experiment times the same version-1 conversion grid on a CUDA device, and records device memory, utilization, and energy per inference when NVML returns samples.

The converted weights still come from the NumPy checkpoint. The question is whether "fewer FLOPs, same or worse latency" still appears on the accelerator that actually runs inference.

## Pinned inputs

| Item | Value |
| --- | --- |
| Checkpoint | `experiments/runs/fashion-mnist-baseline.npz`, seed 0 |
| Data | Official Fashion-MNIST |
| Grid | The version-1 grid from `nef.convert.grid.build_configurations`. Recovery is 400 Adam steps, learning rate 0.001, batch 128, seed 0 |
| Baseline integrity | Re-score the checkpoint with the NumPy float64 path. Must lie within 0.0001 of 0.8827 or the command exits |
| Quality floor | 0.99 of the NumPy re-scored baseline accuracy |
| Device | CUDA device 0. CPU is not a substitute for this protocol |
| Dtype on device | float32. Weights and the timed batch are cast when loaded onto the device. Quality for the choice uses the GPU float32 predictions |
| Timing | Batch 64 already resident on device. 20 discarded warmup iterations, 100 timed iterations. Latency is measured with CUDA events after `torch.cuda.synchronize`. Throughput is timed examples divided by the sum of the timed durations |
| Host transfer | Host-to-device copy of the timed batch is measured once, outside the timed loop, and reported separately. It is not part of p50, p95, or throughput |
| Memory | Peak bytes allocated by the PyTorch CUDA caching allocator for that configuration, after `torch.cuda.reset_peak_memory_stats` before warmup. This is not the NVML process footprint |
| Utilization | Mean and max GPU utilization percent from NVML samples taken during the timed loop, when NVML is present |
| Energy | When NVML reports instantaneous power, energy for the timed loop is mean power in watts times the sum of the timed durations in seconds. Energy per inference is that joule total divided by `repeats * batch_size`. When NVML is absent or power is unavailable, energy columns stay empty and the report does not claim an energy number |

## What each configuration reports

For every configuration in the version-1 grid:

- Test accuracy and agreement from the GPU float32 predict path on the full test set.
- Dominant FLOPs and stored bytes from the version-1 shape counts (unchanged by the device).
- CUDA-event median and p95 latency, and throughput, for the device-resident batch.
- Peak allocated VRAM for that configuration.
- NVML utilization and energy per inference when those readings exist.

Accuracy does not have to match the NumPy float64 score within 1e-12. Float32 on device is a different kernel. The NumPy re-score exists only to prove the checkpoint is the published baseline.

## Choice under the floor

Among configurations whose GPU float32 test accuracy is at least the floor, choose the highest CUDA-event throughput. The floor is not lowered. If none qualify, the report says so and names the closest configuration.

## When the machine has no CUDA device

The command must not invent GPU timings. It writes a status note that names the host, records `cuda=false`, and leaves the results table empty. Exit code 2. With `--publish`, that status note is what lands in `docs/report/gpu-protocol.md`.

`--probe` prints CUDA and NVML capability and exits 0 without scoring the grid.

## Checks that fail the run

- The NumPy baseline re-score is outside 0.8827 ± 0.0001.
- CUDA was required and `torch.cuda.is_available()` is false (unless the status-note path above already handled it).
- A low-rank network is built with ReLU between the factors.
- One configuration throws. Finished rows are written, the failed name is recorded, and the process exits with an error.

`pytest` covers device probing, the missing-CUDA status note, CUDA-event latency summarization with a fake timer, NVML absence leaving energy empty, and module construction on CPU for the float32 path, without requiring a GPU.

```bash
pip install -e ".[parity,gpu,plot]"
python -m nef.gpu --probe
python -m nef.gpu --quality-floor 0.99 --publish docs/report
```

## Artifacts

A measured run writes `experiments/runs/gpu/results.csv` and `report.md`. With `--publish` it writes `docs/report/gpu-protocol.md`. That note does not replace `docs/report/v1-fashion-mnist.md` or the CPU PyTorch note.

## Out of this experiment

A new conversion grid, a longer recovery, changing the floor, Apple MPS as a substitute for CUDA in the first measured table, and rewriting the version-1 report. Layer sensitivity stays its own note.

## Handoff

Status: implemented. The first publish on the cloud host recorded `cuda_available=False` and wrote the status note instead of a timing table. Decisions in this file were not changed after that probe. A measured table appears when the same command runs on a machine with a CUDA device.

The command is `python -m nef.gpu --quality-floor 0.99 --publish docs/report`. The note is [docs/report/gpu-protocol.md](../report/gpu-protocol.md).

Checks that ran: device probe, missing-CUDA status note, energy helpers leaving None when power is missing, float32 low-rank identity activations, scaled INT8 matching NumPy on CPU float64, rejection of a CPU device in `measure_gpu`, and the CUDA tiny-net timing when a device is present.
