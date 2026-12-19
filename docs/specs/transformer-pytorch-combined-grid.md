# Transformer PyTorch runtime of the combination grid, specification

This file is pinned before the run. The dual-kernel note timed the transformer grid before head prune was combined with FFN prune 30%. The NumPy report now includes four combination rows. On that NumPy run, `head prune 1 + ffn prune 30% + recover` measured 3852.4 examples per second and scored 0.8626, under the 0.8657 floor. The previous PyTorch table moved head-prune throughput much more than NumPy did. This experiment times the current published grid again under NumPy and PyTorch in one process, so that ranking is not a NumPy-only result.

PyTorch is still not the system under study for the math. Converted weights still come from the NumPy checkpoint. Protocol matches `docs/specs/transformer-pytorch-runtime.md`.

## Pinned inputs

| Item | Value |
| --- | --- |
| Checkpoint | `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, seed 0 |
| Data | Official Fashion-MNIST |
| Grid | `nef.transformer.convert.build_configurations`, including the four rows `head prune 1/2 + ffn prune 30%` and the same names with `+ recover`. Recovery stays 400 Adam steps, learning rate 0.001, batch 128, seed 0 |
| Baseline test accuracy | NumPy float64 re-score. Must lie within 0.0001 of 0.8744 or the command exits |
| Quality floor | 0.99 of the re-scored baseline accuracy, reported as 0.8657 |
| Timing | Batch 64, 20 discarded warmups, 100 timed iterations. NumPy first, then PyTorch, serially per configuration |
| Threads | One BLAS thread for NumPy when the runtime allows it. `torch.set_num_threads(1)` for the PyTorch timed loop |
| Device | CPU only. CUDA stays unused even if the wheel reports a CUDA build |
| Dtype | float64. Scaled INT8 keeps int8 codes and float64 scales, biases, and activations |

## What each runtime times

Same predict paths as the earlier transformer dual-kernel specification. A combined row uses the kept head count and the kept FFN width. The PyTorch forward reads both from the converted weights. Accuracy on NumPy and PyTorch must agree within absolute 1e-12 for every configuration. A larger gap fails the run.

FLOPs and stored bytes stay the shape counts from the converted parameters.

## Choice under the floor

Each runtime picks the highest throughput among rows at or above the floor. The floor is not lowered. If the two choices differ, that difference is the result. `docs/report/transformer.md` keeps its NumPy table. Only the sentence that describes the dual-kernel note is updated after this run.

## Checks that fail the run

- Baseline re-score outside 0.8744 ± 0.0001
- A missing combination row
- A combination row whose head count is not `4 - n_drop`
- A combination row whose FFN hidden width is not the width of `ffn prune 30%`
- A combination row whose QKV still has 192 output units
- A combination row whose residual width is not 64
- Any NumPy and PyTorch accuracy gap above 1e-12
- A head-pruned block forwarded as if it still had four heads
- CUDA selected when a CPU device was required
- One configuration throws. Finished rows are written and the process exits with an error

`pytest` covers logit agreement on a combined head-and-FFN prune, the existing head-prune and factor agreements, and the accuracy-mismatch stop.

```bash
pip install -e ".[parity]"
python -m nef.transformer.runtime --quality-floor 0.99 --publish docs/report
```

## Artifacts

The run writes `experiments/runs/transformer-runtime/` and, with `--publish`, `docs/report/transformer-pytorch-runtime.md`. That note replaces the previous dual-kernel table. It does not replace the MLP PyTorch-runtime note.

## Out of this experiment

GPU timing, a new conversion, INT8 or low-rank of a combined net, a longer recovery, and changing the floor.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-pytorch-runtime.md`. Both runtimes chose **ffn prune 30% + recover**. Head prune 1 + ffn prune 30% + recover scored 0.8626 and was faster than that choice on both kernels, still under the floor. Decisions in this file were not changed after those scores.
