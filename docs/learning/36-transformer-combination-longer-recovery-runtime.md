# The combination longer-recovery rows under PyTorch

The 800-step NumPy run cleared both combination misses and still chose `ffn prune 30% + recover`. That clear and that ranking had not been timed under a second kernel. This note is the re-time of the same six rows.

The specification is [docs/specs/transformer-combination-longer-recovery-runtime.md](../specs/transformer-combination-longer-recovery-runtime.md). The table is [the combination longer-recovery PyTorch-runtime report](../report/transformer-combination-longer-recovery-runtime.md).

## What survived

Accuracy matched NumPy within 1e-12 on all six rows, and each NumPy accuracy matched the published combination longer-recovery note within 0.0001.

Both runtimes choose **ffn prune 30% + recover**. Accuracy is 0.8688. NumPy measured 3,741.2 examples per second. PyTorch measured 11,038.5.

In the same run, `block 0 head prune 1 + block 0 ffn prune 30% + recover 800` scored 0.8731 and cleared the 0.8657 floor. It measured 3,241.7/s on NumPy and 11,019.1/s on PyTorch. That is slower than the floor choice on both kernels.

`block 1 head prune 1 + block 0 ffn prune 30% + recover 800` scored 0.8738 and cleared the floor. It measured 3,293.9/s on NumPy and 10,854.7/s on PyTorch. That is also slower than the floor choice on both kernels.

The 400-step rows repeated 0.8648 and 0.8642 and still miss the floor. On PyTorch those misses measured 11,260.0/s and 11,383.5/s. The floor keeps them out of the choice.

## What stayed separate

The NumPy combination longer-recovery note, the 400-step combination tables, and the earlier dual-kernel notes were not rewritten. This note is the dual-kernel measurement of the 800-step combination rows.

## What this does not say

The transformer GPU protocol is [37-transformer-gpu.md](37-transformer-gpu.md). This host published a no-CUDA status note rather than inventing device timings. The recovery budget stayed 800 steps. This run recovered only the two combination rows that missed the floor after 400 steps.
