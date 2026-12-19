# Transformer block-0 head recovery

Dropping one head in block 0 and recovering for 400 steps stopped at 0.8644, under the 0.8657 floor. This note times that conversion again after 800 Adam steps.

The specification is `docs/specs/transformer-block0-head-recovery.md`. The published transformer grid and the sensitivity notes are unchanged. The floor is not lowered.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. Timed loop: BLAS threads openblas=1.

The frozen transformer scored test accuracy 0.8744. The floor is 0.99 of that, 0.8657.

Reference recovery is 400 Adam steps. The longer budget is 800 steps. Learning rate 0.001, batch 128, seed 0.

Latency times one batch of 64. 20 warmups discarded, 100 timed. Throughput is timed examples over the sum of timed durations.

## Results

| Config | Acc | Agree | FLOPs | Bytes | p50 ms | /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 1.0000 | 2477824 | 576592 | 22.220 | 2880.4 |
| ffn prune 30% + recover | 0.8688 | 0.9222 | 2147072 | 498160 | 16.953 | 3773.2 |
| block 0 head prune 1 + recover | 0.8644 | 0.9101 | 2320064 | 543440 | 21.873 | 2922.8 |
| block 0 head prune 1 + recover 800 | 0.8716 | 0.9084 | 2320064 | 543440 | 22.228 | 2877.7 |

## Choice under the floor

**ffn prune 30% + recover**, accuracy 0.8688, throughput 3773.2 examples per second.

## Reading

block 0 head prune 1 + recover 800 scored 0.8716 at 2877.7/s, against 0.8644 after 400 steps. The floor is 0.8657, so the 800-step row clears the floor.
block 0 head prune 1 + recover 800 clears the floor at 2877.7/s, slower than ffn prune 30% + recover at 3773.2/s.

## Limitations

NumPy float64 on CPU, one batch size. The longer budget is 800 steps only. This run recovers one head drop in block 0. The 400-step transformer report, the sensitivity notes, and the earlier 800-step notes are separate measurements.
