# Transformer block-1 head plus block-0 FFN prune

Pruning 30% of the block-0 FFN scored 0.8529 and recovered to 0.8691. Dropping one head in block 1 recovered to 0.8678 and cleared the floor. This note times those two cuts together.

The specification is `docs/specs/transformer-block1-head-block0-ffn.md`. The published transformer grid, the sensitivity notes, the 800-step notes, the earlier mixed-site notes, and the same-block notes are unchanged. The floor is not lowered.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. Timed loop: BLAS threads openblas=1.

The frozen transformer scored test accuracy 0.8744. The floor is 0.99 of that, 0.8657.

Recovery is 400 Adam steps, learning rate 0.001, batch 128, seed 0.

Latency times one batch of 64. 20 warmups discarded, 100 timed. Throughput is timed examples over the sum of timed durations.

## Results

| Config | Acc | Agree | FLOPs | Bytes | p50 ms | /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 1.0000 | 2477824 | 576592 | 22.408 | 2818.7 |
| ffn prune 30% + recover | 0.8688 | 0.9222 | 2147072 | 498160 | 17.340 | 3666.7 |
| block 0 ffn prune 30% | 0.8529 | 0.9387 | 2312448 | 537376 | 19.512 | 3276.2 |
| block 1 head prune 1 + recover | 0.8678 | 0.9140 | 2320064 | 543440 | 21.990 | 2909.5 |
| block 1 head prune 1 + block 0 ffn prune 30% | 0.8326 | 0.8989 | 2154688 | 504224 | 19.277 | 3316.7 |
| block 1 head prune 1 + block 0 ffn prune 30% + recover | 0.8642 | 0.9075 | 2154688 | 504224 | 19.220 | 3320.2 |

## Choice under the floor

**ffn prune 30% + recover**, accuracy 0.8688, throughput 3666.7 examples per second.

## Reading

block 1 head prune 1 + block 0 ffn prune 30% scored 0.8326 at 3316.7/s and misses the floor. After recovery it scored 0.8642 at 3320.2/s and still misses the floor of 0.8657.
block 0 ffn prune 30% scored 0.8529 at 3276.2/s.

## Limitations

NumPy float64 on CPU, one batch size. Recovery stayed at 400 steps. This run combines one head drop in block 1 with a 30% FFN prune in block 0. The 400-step transformer report, the sensitivity notes, the 800-step notes, the earlier mixed-site notes, and the same-block notes are separate measurements.
