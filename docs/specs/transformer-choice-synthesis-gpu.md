# Transformer choice synthesis on a CUDA device, specification

This file is pinned before the run. The synthesis run named the transformer choice on CPU: `int8 of head prune 1 + ffn prune 30% + recover 800`. The published transformer GPU protocol times the older 400-step grid, which does not include that row. This experiment times the same seven synthesis rows on a CUDA device, and records device memory, utilization, and energy per inference when NVML returns samples.

The converted weights still come from the NumPy transformer checkpoint. The question is whether the CPU synthesis choice still wins once the forward runs as a dense device kernel. The published CPU tables, the synthesis note, and `docs/specs/transformer-gpu.md` are not rewritten. The MLP version-1 grid stays on `python -m nef.gpu`.

The frozen baseline is unchanged: `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, test accuracy **0.8744**. The floor stays `0.99 * 0.8744 = 0.865656`, reported as 0.8657.

## Rows in this run

The seven rows are the synthesis rows from `docs/specs/transformer-choice-synthesis.md`, rebuilt the same way.

| Row | Published CPU accuracy |
| --- | ---: |
| baseline | 0.8744 |
| ffn prune 30% + recover | 0.8688 |
| int8 of ffn prune 30% + recover | 0.8691 |
| head prune 1 + ffn prune 30% + recover 800 | 0.8678 |
| int8 of head prune 1 + ffn prune 30% + recover 800 | 0.8685 |
| ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 0.8683 |
| int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 0.8678 |

Recovery budgets stay 400 and 800. The combined 800-step row recovers 800 steps from the converted net. The 800-step post-factor recovery starts from the factored net, after 400 steps on the pruned net. No recovery runs after quantization. Dequant INT8 expands the recovered weights to float and then runs the float forward. Scaled INT8 is out of this run: the synthesis choice is a dequant row, and no scaled row beat the float choice on both CPU kernels.

## Shapes

| Row | FLOPs | Float bytes |
| --- | ---: | ---: |
| ffn prune 30% + recover | 2147072 | 498160 |
| int8 of ffn prune 30% + recover | 2147072 | 498160 |
| head prune 1 + ffn prune 30% + recover 800 | 1831552 | 431856 |
| int8 of head prune 1 + ffn prune 30% + recover 800 | 1831552 | 431856 |
| ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 1698816 | 393200 |
| int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 1698816 | 393200 |

The combined rows keep 3 heads and FFN width 90 in both blocks. The factored rows keep 4 heads, expand width 90, and rank 16. Residual width stays 64. A factored FFN keeps identity between paired factors and GELU only after the expand pair.

## Pinned inputs

| Item | Value |
| --- | --- |
| Checkpoint | `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, seed 0 |
| Data | Official Fashion-MNIST |
| Baseline integrity | Re-score the checkpoint with the NumPy float64 path. Must lie within 0.0001 of 0.8744 or the command exits |
| Quality floor | 0.99 of the NumPy re-scored baseline accuracy |
| Device | CUDA device 0. CPU is not a substitute for this protocol |
| Dtype on device | float32. Weights and the timed batch are cast when loaded onto the device. Quality for the choice uses the GPU float32 predictions |
| Timing | Batch 64 already resident on device. 20 discarded warmup iterations, 100 timed iterations. Latency is measured with CUDA events after `torch.cuda.synchronize`. Throughput is timed examples divided by the sum of the timed durations |
| Host transfer | Host-to-device copy of the timed batch is measured once, outside the timed loop, and reported separately. It is not part of p50, p95, or throughput |
| Memory | Peak bytes allocated by the PyTorch CUDA caching allocator for that configuration, after `torch.cuda.reset_peak_memory_stats` before warmup |
| Utilization | Mean and max GPU utilization percent from NVML samples taken during the timed loop, when NVML is present |
| Energy | When NVML reports instantaneous power, energy for the timed loop is mean power in watts times the sum of the timed durations in seconds. Energy per inference is that joule total divided by `repeats * batch_size`. When NVML is absent or power is unavailable, energy columns stay empty |

Accuracy does not have to match the published CPU float64 score within 1e-12. Float32 on device is a different kernel. The published CPU accuracies stay the record of the CPU run. The NumPy re-score exists only to prove the checkpoint is the published baseline.

## Choice under the floor

Among these seven rows whose GPU float32 test accuracy is at least the floor, choose the highest CUDA-event throughput. The floor is not lowered. If none qualify, the report says so and names the closest row. The note compares that GPU choice with the CPU synthesis choice `int8 of head prune 1 + ffn prune 30% + recover 800`. The published transformer table and the CPU synthesis note are not rewritten.

## When the machine has no CUDA device

The command must not invent GPU timings. It writes a status note that names the host, records `cuda=false`, and leaves the results table empty. Exit code 2. With `--publish`, that status note is what lands in `docs/report/transformer-choice-synthesis-gpu.md`. The no-CUDA path does not rebuild the seven rows.

`--probe` prints CUDA and NVML capability and exits 0 without scoring the rows.

## Checks that fail the run

- The NumPy baseline re-score is outside 0.8744 ± 0.0001.
- CUDA was required and `torch.cuda.is_available()` is false, unless the status-note path above already handled it.
- A missing row, or a row whose name order differs from the pinned list.
- A shape, FLOP count, or float byte count other than the pinned table.
- A factored row whose FFN is not four maps.
- A factored FFN built with GELU between paired factors.
- A head-pruned block forwarded as if it still had four heads.
- A dequant INT8 row that does not keep the float byte count of its recovered net.
- One row throws. Finished rows are written, the failed name is recorded, and the process exits with an error.

`pytest` covers the pinned row list, the missing-CUDA status note, and the float32 CPU device path for the combined INT8 row and the factored INT8 row, without requiring a GPU for the default suite.

```bash
pip install -e ".[parity,gpu]"
python -m nef.transformer.choice_synthesis_gpu --probe
python -m nef.transformer.choice_synthesis_gpu --quality-floor 0.99 --publish docs/report
```

## Artifacts

A measured run writes `experiments/runs/transformer-choice-synthesis-gpu/results.csv` and `report.md`. With `--publish` it writes `docs/report/transformer-choice-synthesis-gpu.md`. That note does not replace `docs/report/transformer-choice-synthesis.md`, `docs/report/transformer-gpu.md`, or the MLP GPU note.

## Out of this experiment

A new conversion grid, a longer recovery, scaled INT8, changing the floor, Apple MPS as a substitute for CUDA, rewriting the CPU reports, timing the older 400-step transformer GPU grid again, and inventing timings on a host without CUDA.

## Handoff

Status: implemented. The first publish on this host recorded `cuda_available=False` and wrote the status note instead of a timing table. Decisions in this file were not changed after that probe. A measured table appears when the same command runs on a machine with a CUDA device.

The command is `python -m nef.transformer.choice_synthesis_gpu --quality-floor 0.99 --publish docs/report`. The note is [docs/report/transformer-choice-synthesis-gpu.md](../report/transformer-choice-synthesis-gpu.md).
