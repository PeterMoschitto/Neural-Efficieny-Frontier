# PyTorch runtime path, specification

This file is pinned before the run. Version 1 timed every conversion in NumPy. This experiment times the same networks again with a dense PyTorch matmul, on the same machine and in the same process as a NumPy re-timing, so a speed difference is not a different host.

PyTorch is still not the system under study for the math. The NumPy network remains the source of the converted weights. The question is which version-1 speed conclusions were properties of NumPy.

## Pinned inputs

| Item | Value |
| --- | --- |
| Checkpoint | `experiments/runs/fashion-mnist-baseline.npz`, seed 0 |
| Data | Official Fashion-MNIST |
| Grid | The version-1 grid from `nef.convert.grid.build_configurations`. Recovery is 400 Adam steps, learning rate 0.001, batch 128, seed 0 |
| Baseline test accuracy | Re-scored. Must lie within 0.0001 of 0.8827 or the command exits |
| Quality floor | 0.99 of the re-scored baseline accuracy |
| Timing | Batch 64, 20 discarded warmup iterations, 100 timed iterations. Throughput is timed examples divided by the sum of the timed durations. NumPy and PyTorch are timed serially for each configuration, NumPy first |
| Threads | NumPy uses the version-1 one-BLAS-thread limit when the runtime allows it. PyTorch uses `torch.set_num_threads(1)` for the timed loop. The recorded thread counts are part of the hardware line |
| Device | CPU only. CUDA is out of this specification even when the installed wheel reports a CUDA build |
| Dtype | float64 for the float and dequant paths. The scaled INT8 path keeps int8 codes and float64 scales, biases, and activations |

## What each runtime times

For every configuration in the version-1 grid:

- **NumPy** uses the same predict function as `python -m nef.bench`: float forward, INT8 dequant expanded to float then multiplied, or INT8 scaled.
- **PyTorch** builds a float64 module from the same `MLPParameters`, including the activation of every layer so a low-rank identity factor has no ReLU. The dequant path copies the dequantized float weights into that module. The scaled path multiplies by the int8 codes and applies the float scale after the product, matching `forward_int8(..., path="scaled")`.

Accuracy and agreement are scored once on the full test set for each runtime. They must agree with each other within absolute 1e-12 on accuracy for every configuration. A larger gap fails the run. Agreement with the NumPy baseline uses the NumPy baseline predictions for both, so the comparison is the same reference.

FLOPs and stored bytes are the version-1 shape counts. They do not change with the runtime.

## Choice under the floor

For each runtime separately, the choice is the highest throughput among configurations whose test accuracy is at least the floor. The floor is not lowered. If the PyTorch choice differs from the NumPy choice, that fact is the result. The version-1 report is not rewritten.

## Checks that fail the run

- The baseline re-score is outside 0.8827 ± 0.0001.
- Any configuration's NumPy and PyTorch accuracies differ by more than 1e-12.
- A low-rank network is built with ReLU between the factors.
- CUDA is selected when a CPU device was required.
- One configuration throws. Finished rows are written, the failed name is recorded, and the process exits with an error.

`pytest` covers module construction for a low-rank network, logit agreement on a tiny net, the scaled INT8 path matching NumPy on a hand example, and the accuracy-mismatch stop, without a full Fashion-MNIST timing.

```bash
pip install -e ".[parity,plot]"
python -m nef.runtime --quality-floor 0.99 --publish docs/report
```

## Artifacts

A run writes `experiments/runs/runtime/results.csv` and `report.md`. With `--publish` it writes `docs/report/pytorch-runtime.md`. That note does not replace `docs/report/v1-fashion-mnist.md`.

## Out of this experiment

GPU timing, NVML, energy, a new conversion grid, a longer recovery, and changing the floor. Layer sensitivity stays its own note. A Mac measurement can be added later as a second hardware line.

## Handoff

Status: implemented and measured once. The decisions in this file were not changed after the run.

The command is `python -m nef.runtime --quality-floor 0.99 --publish docs/report`. The measured note is [docs/report/pytorch-runtime.md](../report/pytorch-runtime.md).

Checks that ran: low-rank identity activations, logit agreement on a tiny net, scaled INT8 matching NumPy, the accuracy-mismatch stop, and one full dual timing of the version-1 grid. Both runtimes chose prune 30% + recover. Scaled INT8 stayed slower than the baseline on both.
