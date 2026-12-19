# Transformer longer recovery

Two transformer conversions stopped at 0.8626 after 400 recovery steps, under the 0.8657 floor. This note times those conversions again after 800 Adam steps.

The specification is `docs/specs/transformer-longer-recovery.md`. The published 400-step transformer grid is unchanged. The floor is not lowered.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. Timed loop: BLAS threads openblas=1.

The frozen transformer scored test accuracy 0.8744. The floor is 0.99 of that, 0.8657.

Reference recovery is 400 Adam steps. The longer budget is 800 steps. Learning rate 0.001, batch 128, seed 0.

Latency times one batch of 64. 20 warmups discarded, 100 timed. Throughput is timed examples over the sum of timed durations.

## Results

| Config | Acc | Agree | FLOPs | Bytes | p50 ms | /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 1.0000 | 2477824 | 576592 | 22.179 | 2881.5 |
| ffn prune 30% + recover | 0.8688 | 0.9222 | 2147072 | 498160 | 17.036 | 3755.4 |
| head prune 1 + recover | 0.8626 | 0.9029 | 2162304 | 510288 | 21.659 | 2953.8 |
| head prune 1 + recover 800 | 0.8714 | 0.9079 | 2162304 | 510288 | 21.972 | 2909.9 |
| head prune 1 + ffn prune 30% + recover | 0.8626 | 0.9025 | 1831552 | 431856 | 16.424 | 3896.7 |
| head prune 1 + ffn prune 30% + recover 800 | 0.8678 | 0.9040 | 1831552 | 431856 | 16.547 | 3864.4 |

## Choice under the floor

**head prune 1 + ffn prune 30% + recover 800**, accuracy 0.8678, throughput 3864.4 examples per second.

## Reading

head prune 1 + recover 800 scored 0.8714 at 2909.9/s, against 0.8626 after 400 steps. The floor is 0.8657, so the 800-step row clears the floor.
head prune 1 + recover 800 clears the floor at 2909.9/s, slower than ffn prune 30% + recover at 3755.4/s.
head prune 1 + ffn prune 30% + recover 800 scored 0.8678 at 3864.4/s, against 0.8626 after 400 steps. The floor is 0.8657, so the 800-step row clears the floor.
head prune 1 + ffn prune 30% + recover 800 is faster than the 400-step reference ffn prune 30% + recover at 3755.4/s.

## Limitations

NumPy float64 on CPU, one batch size. The longer budget is 800 steps only. The 400-step transformer report and the dual-kernel note are separate measurements. This run does not re-time the rest of the conversion grid.
