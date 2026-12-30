# Plan

The lab question is unchanged. Train a Fashion-MNIST network from scratch, freeze it, convert copies, and name the fastest conversion that keeps at least 99% of that model's own test accuracy. Theoretical cost, measured speed, and model quality stay separate.

Version 1 answered that question for the MLP. The published choice is `prune 30% + recover`. The published transformer table answered the same 400-step grid. That choice is `ffn prune 30% + recover`. Later notes measured further conversions and kept those published tables unchanged.

## What this plan stops

Further near-miss recoveries, and INT8 of rows that have not already beaten the published transformer choice on both NumPy and PyTorch, do not change the lab answer. Those slices stay unpublished unless a later measurement shows they can.

## What this plan does next

1. Done. The synthesis run is [report/transformer-choice-synthesis.md](report/transformer-choice-synthesis.md). Both runtimes choose `int8 of head prune 1 + ffn prune 30% + recover 800`, accuracy 0.8685, at 3844.0/s on NumPy and 12970.5/s on PyTorch. The published transformer table keeps its 400-step choice.
2. Done. The README and the dashboard lead with the MLP choice and this transformer choice.
3. The synthesis GPU protocol is [specs/transformer-choice-synthesis-gpu.md](specs/transformer-choice-synthesis-gpu.md). It times the seven synthesis rows, including the named transformer choice. This host published a no-CUDA status note rather than inventing device timings. The MLP version-1 grid stays on `python -m nef.gpu`. A measured GPU table still waits on a CUDA device.
4. Done. The repeat timing is [report/transformer-choice-repeat.md](report/transformer-choice-repeat.md). Over 14 balanced rounds the combined head-and-FFN prune stays ahead of the other candidates on both runtimes. Its INT8 and float versions differ by less than 0.1%, so the repeat run does not confirm a single transformer choice.
5. Done. The README and the dashboard lead with those two results. The full command list is [commands.md](commands.md).
6. Done. The repository has an MIT license, and the dashboard is published to GitHub Pages from `main`.

The earlier reports remain the record of each separate run.
