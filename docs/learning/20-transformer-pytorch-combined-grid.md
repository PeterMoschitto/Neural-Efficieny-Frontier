# The combination grid under PyTorch

The NumPy transformer report already showed that head prune plus FFN prune 30% can be faster after recovery and still miss the floor. The dual-kernel note at that point still stopped at the grid before those four rows. This note is the re-time of the current grid.

The specification is [docs/specs/transformer-pytorch-combined-grid.md](../specs/transformer-pytorch-combined-grid.md). The table is [the transformer PyTorch-runtime report](../report/transformer-pytorch-runtime.md).

## What the re-time found

Accuracy matched NumPy within 1e-12 on all 25 rows. Both runtimes still choose **ffn prune 30% + recover**: 3751.3 examples per second on NumPy, 11088.7 on PyTorch, accuracy 0.8688.

`head prune 1 + ffn prune 30% + recover` measured 3856.2/s on NumPy and 13090.4/s on PyTorch. Both rates beat the floor choice. The accuracy is 0.8626, under 0.8657.

`head prune 2 + ffn prune 30%` is the fastest row on both kernels and scores 0.5174. Recovery brings that combination to 0.8423, still under the floor.

## Choice

The floor was not lowered. The speed winner under 0.8657 remains **ffn prune 30% + recover** on NumPy and on PyTorch.

## What this does not say

This host has no CUDA device. GPU timing is still unmeasured. This dual-kernel table uses the 400-step budget. The 800-step NumPy follow-on is [21-transformer-longer-recovery.md](21-transformer-longer-recovery.md).
