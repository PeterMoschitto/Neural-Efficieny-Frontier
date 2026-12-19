# Transformer PyTorch runtime path, specification

This file is pinned before the run. The transformer grid has been timed only in NumPy. This experiment times the same published conversion grid again with a float64 PyTorch forward, on the same machine and in the same process as a NumPy re-timing, so a speed difference is not a different host.

PyTorch is still not the system under study for the math. The NumPy transformer remains the source of the converted weights. The question is which transformer speed conclusions were properties of NumPy.

## Pinned inputs

| Item | Value |
| --- | --- |
| Checkpoint | `experiments/runs/fashion-mnist-transformer.npz`, format `nef-transformer-v1`, seed 0 |
| Data | Official Fashion-MNIST |
| Grid | The published transformer grid from `nef.transformer.convert.build_configurations`, including explicit FFN factors, scaled INT8, and attention-head prune. Recovery is 400 Adam steps, learning rate 0.001, batch 128, seed 0 |
| Baseline test accuracy | Re-scored with the NumPy float64 path. Must lie within 0.0001 of 0.8744 or the command exits |
| Quality floor | 0.99 of the re-scored baseline accuracy |
| Timing | Batch 64, 20 discarded warmup iterations, 100 timed iterations. Throughput is timed examples divided by the sum of the timed durations. NumPy and PyTorch are timed serially for each configuration, NumPy first |
| Threads | NumPy uses the one-BLAS-thread limit when the runtime allows it. PyTorch uses `torch.set_num_threads(1)` for the timed loop. The recorded thread counts are part of the hardware line |
| Device | CPU only. CUDA is out of this specification even when the installed wheel reports a CUDA build |
| Dtype | float64 for the float and dequant paths. The scaled INT8 path keeps int8 codes and float64 scales, biases, and activations |

## What each runtime times

For every configuration in the published transformer grid:

- **NumPy** uses the same predict function as `python -m nef.transformer.bench`: float forward, INT8 dequant expanded to float then multiplied, or INT8 scaled.
- **PyTorch** builds a float64 forward from the same converted parameters. LayerNorm, the tanh GELU approximation, attention head split, and explicit FFN maps follow the NumPy definitions. A factored FFN keeps identity between paired factors and GELU only after the expand pair. The dequant path copies the dequantized float weights into that forward. The scaled path multiplies by the int8 codes and applies the float scale after the product, matching `predict_scaled`.

Accuracy and agreement are scored once on the full test set for each runtime. They must agree with each other within absolute 1e-12 on accuracy for every configuration. A larger gap fails the run. Agreement with the NumPy baseline uses the NumPy baseline predictions for both, so the comparison is the same reference.

FLOPs and stored bytes are the transformer shape counts already published. They do not change with the runtime.

## Choice under the floor

For each runtime separately, the choice is the highest throughput among configurations whose test accuracy is at least the floor. The floor is not lowered. If the PyTorch choice differs from the NumPy choice, that fact is the result. The NumPy transformer report is not rewritten.

## Checks that fail the run

- The baseline re-score is outside 0.8744 ± 0.0001.
- Any configuration's NumPy and PyTorch accuracies differ by more than 1e-12.
- A factored FFN is built with GELU between paired factors.
- A head-pruned block is forwarded as if it still had four heads.
- CUDA is selected when a CPU device was required.
- One configuration throws. Finished rows are written, the failed name is recorded, and the process exits with an error.

`pytest` covers logit agreement on a tiny transformer, a head-pruned net, an explicit-factor FFN, the scaled INT8 path matching NumPy on a small batch, and the accuracy-mismatch stop, without a full Fashion-MNIST timing.

```bash
pip install -e ".[parity]"
python -m nef.transformer.runtime --quality-floor 0.99 --publish docs/report
```

## Artifacts

A run writes `experiments/runs/transformer-runtime/results.csv` and `report.md`. With `--publish` it writes `docs/report/transformer-pytorch-runtime.md`. That note does not replace `docs/report/transformer.md` or the MLP PyTorch-runtime note.

## Out of this experiment

GPU timing, NVML, energy, a new conversion grid, combining head prune with other conversions, a longer recovery, and changing the floor. The MLP PyTorch-runtime note stays the version-1 dual-kernel record.

## Handoff

Status: executed. Measured results are in `docs/report/transformer-pytorch-runtime.md`. Both runtimes chose **ffn prune 30% + recover**. Decisions in this file were not changed after those scores.

The command is `python -m nef.transformer.runtime --quality-floor 0.99 --publish docs/report`.
