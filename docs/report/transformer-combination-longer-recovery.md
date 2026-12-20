# Transformer combination longer recovery

Two combination rows stopped under the 0.8657 floor after 400 recovery steps. The block-0 same-block row scored 0.8648. The remaining mixed-site row scored 0.8642. This note times those conversions again after 800 Adam steps.

The specification is `docs/specs/transformer-combination-longer-recovery.md`. The published transformer grid, the 400-step combination notes, and the earlier 800-step notes are unchanged. The floor is not lowered.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. Timed loop: BLAS threads openblas=1.

The frozen transformer scored test accuracy 0.8744. The floor is 0.99 of that, 0.8657.

Reference recovery is 400 Adam steps. The longer budget is 800 steps. Learning rate 0.001, batch 128, seed 0.

Latency times one batch of 64. 20 warmups discarded, 100 timed. Throughput is timed examples over the sum of timed durations.

## Results

| Config | Acc | Agree | FLOPs | Bytes | p50 ms | /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 1.0000 | 2477824 | 576592 | 22.139 | 2888.6 |
| ffn prune 30% + recover | 0.8688 | 0.9222 | 2147072 | 498160 | 17.046 | 3751.1 |
| block 0 head prune 1 + block 0 ffn prune 30% + recover | 0.8648 | 0.9101 | 2154688 | 504224 | 19.500 | 3279.4 |
| block 0 head prune 1 + block 0 ffn prune 30% + recover 800 | 0.8731 | 0.9078 | 2154688 | 504224 | 19.695 | 3248.1 |
| block 1 head prune 1 + block 0 ffn prune 30% + recover | 0.8642 | 0.9075 | 2154688 | 504224 | 19.161 | 3339.1 |
| block 1 head prune 1 + block 0 ffn prune 30% + recover 800 | 0.8738 | 0.9195 | 2154688 | 504224 | 19.257 | 3319.9 |

## Choice under the floor

**ffn prune 30% + recover**, accuracy 0.8688, throughput 3751.1 examples per second.

## Reading

block 0 head prune 1 + block 0 ffn prune 30% + recover 800 scored 0.8731 at 3248.1/s, against 0.8648 after 400 steps. The floor is 0.8657, so the 800-step row clears the floor.
block 0 head prune 1 + block 0 ffn prune 30% + recover 800 clears the floor at 3248.1/s, slower than ffn prune 30% + recover at 3751.1/s.
block 1 head prune 1 + block 0 ffn prune 30% + recover 800 scored 0.8738 at 3319.9/s, against 0.8642 after 400 steps. The floor is 0.8657, so the 800-step row clears the floor.
block 1 head prune 1 + block 0 ffn prune 30% + recover 800 clears the floor at 3319.9/s, slower than ffn prune 30% + recover at 3751.1/s.

## Limitations

NumPy float64 on CPU, one batch size. The longer budget is 800 steps only. This run recovers the two combination rows that missed the floor after 400 steps. The 400-step transformer report, the combination notes, and the earlier 800-step notes are separate measurements.
