# Transformer GPU protocol, specification

This file is pinned before the run. The transformer conversion grid has been timed on CPU under NumPy and under float64 PyTorch. This experiment times that same published grid on a CUDA device, and records device memory, utilization, and energy per inference when NVML returns samples.

The converted weights still come from the NumPy transformer checkpoint. The question is whether the CPU floor choice, `ffn prune 30% + recover`, still wins once the forward runs as a dense device kernel.

## Pinned inputs

| Item | Value |
| --- | --- |
| Checkpoint | `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, seed 0 |
| Data | Official Fashion-MNIST |
| Grid | The published transformer grid from `nef.transformer.convert.build_configurations`, including explicit FFN factors, scaled INT8, and attention-head prune. Recovery is 400 Adam steps, learning rate 0.001, batch 128, seed 0 |
| Baseline integrity | Re-score the checkpoint with the NumPy float64 path. Must lie within 0.0001 of 0.8744 or the command exits |
| Quality floor | 0.99 of the NumPy re-scored baseline accuracy |
| Device | CUDA device 0. CPU is not a substitute for this protocol |
| Dtype on device | float32. Weights and the timed batch are cast when loaded onto the device. Quality for the choice uses the GPU float32 predictions |
| Timing | Batch 64 already resident on device. 20 discarded warmup iterations, 100 timed iterations. Latency is measured with CUDA events after `torch.cuda.synchronize`. Throughput is timed examples divided by the sum of the timed durations |
| Host transfer | Host-to-device copy of the timed batch is measured once, outside the timed loop, and reported separately. It is not part of p50, p95, or throughput |
| Memory | Peak bytes allocated by the PyTorch CUDA caching allocator for that configuration, after `torch.cuda.reset_peak_memory_stats` before warmup. This is not the NVML process footprint |
| Utilization | Mean and max GPU utilization percent from NVML samples taken during the timed loop, when NVML is present |
| Energy | When NVML reports instantaneous power, energy for the timed loop is mean power in watts times the sum of the timed durations in seconds. Energy per inference is that joule total divided by `repeats * batch_size`. When NVML is absent or power is unavailable, energy columns stay empty and the report does not claim an energy number |

## What each configuration reports

For every configuration in the published transformer grid:

- Test accuracy and agreement from the GPU float32 predict path on the full test set.
- Dominant FLOPs and stored bytes from the transformer shape counts (unchanged by the device).
- CUDA-event median and p95 latency, and throughput, for the device-resident batch.
- Peak allocated VRAM for that configuration.
- NVML utilization and energy per inference when those readings exist.

Accuracy does not have to match the NumPy float64 score within 1e-12. Float32 on device is a different kernel. The NumPy re-score exists only to prove the checkpoint is the published baseline.

A factored FFN keeps identity between paired factors and GELU only after the expand pair. The scaled INT8 path keeps int8 codes on device and applies float32 scales after the product.

## Choice under the floor

Among configurations whose GPU float32 test accuracy is at least the floor, choose the highest CUDA-event throughput. The floor is not lowered. If none qualify, the report says so and names the closest configuration.

## When the machine has no CUDA device

The command must not invent GPU timings. It writes a status note that names the host, records `cuda=false`, and leaves the results table empty. Exit code 2. With `--publish`, that status note is what lands in `docs/report/transformer-gpu.md`.

`--probe` prints CUDA and NVML capability and exits 0 without scoring the grid.

## Checks that fail the run

- The NumPy baseline re-score is outside 0.8744 ± 0.0001.
- CUDA was required and `torch.cuda.is_available()` is false (unless the status-note path above already handled it).
- A factored FFN is built with GELU between paired factors.
- A head-pruned block is forwarded as if it still had four heads.
- One configuration throws. Finished rows are written, the failed name is recorded, and the process exits with an error.

`pytest` covers device probing reuse, the missing-CUDA status note, CUDA-event latency summarization with a fake timer when a device is present, NVML absence leaving energy empty, and module construction on CPU for the float32 path, without requiring a GPU for the default suite.

```bash
pip install -e ".[parity,gpu]"
python -m nef.transformer.gpu --probe
python -m nef.transformer.gpu --quality-floor 0.99 --publish docs/report
```

## Artifacts

A measured run writes `experiments/runs/transformer-gpu/results.csv` and `report.md`. With `--publish` it writes `docs/report/transformer-gpu.md`. That note does not replace `docs/report/transformer.md`, the CPU PyTorch note, or the MLP GPU note.

## Out of this experiment

A new conversion grid, a longer recovery, changing the floor, Apple MPS as a substitute for CUDA in the first measured table, rewriting the CPU transformer reports, and inventing timings on a host without CUDA.

## Handoff

Status: implemented. The first publish on the cloud host recorded `cuda_available=False` and wrote the status note instead of a timing table. Decisions in this file were not changed after that probe. A measured table appears when the same command runs on a machine with a CUDA device.

The command is `python -m nef.transformer.gpu --quality-floor 0.99 --publish docs/report`. The note is [docs/report/transformer-gpu.md](../report/transformer-gpu.md).

Checks that ran: device probe reuse, missing-CUDA status note, float32 CPU device path against NumPy, factored FFN identity between paired factors, head-pruned forward, scaled INT8 float32 path against NumPy, rejection of a CPU device in `measure_transformer_gpu`, and the CUDA tiny-net timing when a device is present.
