# Plan

The lab question is unchanged. Train a Fashion-MNIST network from scratch, freeze it, convert copies, and name the fastest conversion that keeps at least 99% of that model's own test accuracy. Theoretical cost, measured speed, and model quality stay separate.

Version 1 answered that question for the MLP. The published choice is `prune 30% + recover`. The published transformer table answered the same 400-step grid. That choice is `ffn prune 30% + recover`. Later notes measured further conversions and kept those published tables unchanged.

## What this plan stops

Further near-miss recoveries, and INT8 of rows that have not already beaten the published transformer choice on both NumPy and PyTorch, do not change the lab answer. Those slices stay unpublished unless a later measurement shows they can.

## What this plan does next

1. Time, in one process, the published transformer choice and every later row that already cleared the 0.8657 floor and already beat that choice on both kernels. Spec: [specs/transformer-choice-synthesis.md](specs/transformer-choice-synthesis.md). The published tables stay unchanged. This note names the transformer choice from that run.
2. Put the MLP choice and the transformer choice at the front of the README and the dashboard.
3. Measure the published grids on a CUDA device when one is available. This host has no CUDA device, so GPU timing stays unmeasured.

The earlier reports remain the record of each separate run.
