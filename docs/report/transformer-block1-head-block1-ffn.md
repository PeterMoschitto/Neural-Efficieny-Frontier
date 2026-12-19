# Transformer block-1 head plus block-1 FFN prune

Block 1 can lose 30% of its FFN and keep the floor with no recovery. Dropping one head in block 1 recovered to 0.8678 and cleared the floor. This note times those two cuts on the same block.

The specification is `docs/specs/transformer-block1-head-block1-ffn.md`. The published transformer grid, the sensitivity notes, the 800-step notes, and the block-0 mixed-site notes are unchanged. The floor is not lowered.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. Timed loop: BLAS threads openblas=1.

The frozen transformer scored test accuracy 0.8744. The floor is 0.99 of that, 0.8657.

Recovery is 400 Adam steps, learning rate 0.001, batch 128, seed 0.

Latency times one batch of 64. 20 warmups discarded, 100 timed. Throughput is timed examples over the sum of timed durations.

## Results

| Config | Acc | Agree | FLOPs | Bytes | p50 ms | /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 1.0000 | 2477824 | 576592 | 22.170 | 2885.1 |
| ffn prune 30% + recover | 0.8688 | 0.9222 | 2147072 | 498160 | 17.009 | 3761.6 |
| block 1 ffn prune 30% | 0.8744 | 0.9787 | 2312448 | 537376 | 19.759 | 3238.3 |
| block 1 head prune 1 + recover | 0.8678 | 0.9140 | 2320064 | 543440 | 21.842 | 2929.5 |
| block 1 head prune 1 + block 1 ffn prune 30% | 0.8542 | 0.9336 | 2154688 | 504224 | 19.466 | 3286.3 |
| block 1 head prune 1 + block 1 ffn prune 30% + recover | 0.8692 | 0.9193 | 2154688 | 504224 | 19.458 | 3288.3 |

## Choice under the floor

**ffn prune 30% + recover**, accuracy 0.8688, throughput 3761.6 examples per second.

## Reading

block 1 head prune 1 + block 1 ffn prune 30% scored 0.8542 at 3286.3/s and misses the floor. After recovery it scored 0.8692 at 3288.3/s and clears the floor of 0.8657.
block 1 ffn prune 30% scored 0.8744 at 3238.3/s.
block 1 head prune 1 + block 1 ffn prune 30% + recover clears the floor at 3288.3/s, slower than ffn prune 30% + recover at 3761.6/s.

## Limitations

NumPy float64 on CPU, one batch size. Recovery stayed at 400 steps. This run combines one head drop in block 1 with a 30% FFN prune in block 1. The 400-step transformer report, the sensitivity notes, the 800-step notes, and the block-0 mixed-site notes are separate measurements.
