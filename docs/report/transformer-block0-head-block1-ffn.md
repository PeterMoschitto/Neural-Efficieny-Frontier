# Transformer block-0 head plus block-1 FFN prune

Block 1 can lose 30% of its FFN and keep the floor with no recovery. Dropping one head in block 0 recovered to 0.8644 and missed the floor. This note times those two cuts together.

The specification is `docs/specs/transformer-block0-head-block1-ffn.md`. The published transformer grid, the sensitivity notes, and the 800-step notes are unchanged. The floor is not lowered.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. Timed loop: BLAS threads openblas=1.

The frozen transformer scored test accuracy 0.8744. The floor is 0.99 of that, 0.8657.

Recovery is 400 Adam steps, learning rate 0.001, batch 128, seed 0.

Latency times one batch of 64. 20 warmups discarded, 100 timed. Throughput is timed examples over the sum of timed durations.

## Results

| Config | Acc | Agree | FLOPs | Bytes | p50 ms | /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 1.0000 | 2477824 | 576592 | 22.397 | 2855.6 |
| ffn prune 30% + recover | 0.8688 | 0.9222 | 2147072 | 498160 | 17.161 | 3727.3 |
| block 1 ffn prune 30% | 0.8744 | 0.9787 | 2312448 | 537376 | 19.917 | 3211.1 |
| block 0 head prune 1 + recover | 0.8644 | 0.9101 | 2320064 | 543440 | 22.111 | 2891.6 |
| block 0 head prune 1 + block 1 ffn prune 30% | 0.8277 | 0.8740 | 2154688 | 504224 | 19.539 | 3268.9 |
| block 0 head prune 1 + block 1 ffn prune 30% + recover | 0.8663 | 0.9092 | 2154688 | 504224 | 19.623 | 3257.9 |

## Choice under the floor

**ffn prune 30% + recover**, accuracy 0.8688, throughput 3727.3 examples per second.

## Reading

block 0 head prune 1 + block 1 ffn prune 30% scored 0.8277 at 3268.9/s and misses the floor. After recovery it scored 0.8663 at 3257.9/s and clears the floor of 0.8657.
block 1 ffn prune 30% scored 0.8744 at 3211.1/s.
block 0 head prune 1 + block 1 ffn prune 30% + recover clears the floor at 3257.9/s, slower than ffn prune 30% + recover at 3727.3/s.

## Limitations

NumPy float64 on CPU, one batch size. Recovery stayed at 400 steps. This run combines one head drop in block 0 with a 30% FFN prune in block 1. The 400-step transformer report, the sensitivity notes, and the 800-step notes are separate measurements.
