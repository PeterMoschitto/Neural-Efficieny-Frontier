# Transformer sensitivity

Which single site of the frozen patch transformer can shrink and still clear the 0.8657 floor?

The specification is `docs/specs/transformer-sensitivity.md`. Each converted row changes one block. The published transformer grid, which cuts both blocks together, is unchanged.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. Timed loop: BLAS threads openblas=1.

The frozen transformer scored test accuracy 0.8744. The floor is 0.99 of that, 0.8657.

Recovery is 400 Adam steps, learning rate 0.001, batch 128, seed 0.

Latency times one batch of 64. 20 warmups discarded, 100 timed. Throughput is timed examples over the sum of timed durations.

A pair is **high** when the unrecovered row clears the floor, **medium** when only the recovered row does, and **low** when the recovered row still misses.

## Results

| Config | Acc | Agree | FLOPs | Bytes | p50 ms | /s | Label |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | 0.8744 | 1.0000 | 2477824 | 576592 | 22.181 | 2884.1 |  |
| block 0 ffn prune 10% | 0.8709 | 0.9777 | 2425600 | 564208 | 21.247 | 3011.1 | high |
| block 0 ffn prune 10% + recover | 0.8728 | 0.9253 | 2425600 | 564208 | 21.185 | 3017.6 | high |
| block 0 ffn prune 20% | 0.8640 | 0.9597 | 2369024 | 550792 | 20.370 | 3141.4 | medium |
| block 0 ffn prune 20% + recover | 0.8727 | 0.9221 | 2369024 | 550792 | 20.374 | 3139.4 | medium |
| block 0 ffn prune 30% | 0.8529 | 0.9387 | 2312448 | 537376 | 19.335 | 3308.6 | medium |
| block 0 ffn prune 30% + recover | 0.8691 | 0.9197 | 2312448 | 537376 | 19.481 | 3281.8 | medium |
| block 1 ffn prune 10% | 0.8748 | 0.9921 | 2425600 | 564208 | 21.458 | 2980.9 | high |
| block 1 ffn prune 10% + recover | 0.8721 | 0.9243 | 2425600 | 564208 | 21.183 | 3018.8 | high |
| block 1 ffn prune 20% | 0.8747 | 0.9848 | 2369024 | 550792 | 20.642 | 3096.6 | high |
| block 1 ffn prune 20% + recover | 0.8742 | 0.9244 | 2369024 | 550792 | 20.568 | 3109.3 | high |
| block 1 ffn prune 30% | 0.8744 | 0.9787 | 2312448 | 537376 | 19.716 | 3244.5 | high |
| block 1 ffn prune 30% + recover | 0.8722 | 0.9238 | 2312448 | 537376 | 19.783 | 3233.6 | high |
| block 0 head prune 1 | 0.8275 | 0.8813 | 2320064 | 543440 | 21.982 | 2910.0 | low |
| block 0 head prune 1 + recover | 0.8644 | 0.9101 | 2320064 | 543440 | 22.132 | 2873.4 | low |
| block 1 head prune 1 | 0.8516 | 0.9308 | 2320064 | 543440 | 21.869 | 2924.6 | medium |
| block 1 head prune 1 + recover | 0.8678 | 0.9140 | 2320064 | 543440 | 21.910 | 2917.4 | medium |

## Reading

Block 1 can lose 30% of its FFN and still clear the floor with no recovery: 0.8744, the same test accuracy as the baseline, at 3244.5 examples per second. Block 0 cannot. Pruning 30% of the block 0 FFN drops accuracy to 0.8529, and 400 recovery steps bring it back to 0.8691. The published both-blocks row `ffn prune 30%` scored 0.8547 before recovery. That unrecovered miss sits next to the block 0 cut, not the block 1 cut.

The same split shows up in the heads. Dropping one head in block 0 recovers only to 0.8644, still under 0.8657. Dropping one head in block 1 recovers to 0.8678. The published both-blocks row `head prune 1 + recover` scored 0.8626, lower than either one-block recovery in this run.

Block 1 FFN prune 10% scored 0.8748 before recovery and 0.8721 after. The label stays high because the unrecovered row cleared the floor. Recovery is extra optimization, and it is not required to stay above a row that already passed.

These one-site rows do not replace the transformer frontier. `block 1 ffn prune 30%` clears the floor and is slower than the published choice `ffn prune 30% + recover`.

block 0 ffn prune 10% scored 0.8709 and 0.8728 after recovery. The pair is high.
block 0 ffn prune 20% scored 0.8640 and 0.8727 after recovery. The pair is medium.
block 0 ffn prune 30% scored 0.8529 and 0.8691 after recovery. The pair is medium.
block 1 ffn prune 10% scored 0.8748 and 0.8721 after recovery. The pair is high.
block 1 ffn prune 20% scored 0.8747 and 0.8742 after recovery. The pair is high.
block 1 ffn prune 30% scored 0.8744 and 0.8722 after recovery. The pair is high.
block 0 head prune 1 scored 0.8275 and 0.8644 after recovery. The pair is low.
block 1 head prune 1 scored 0.8516 and 0.8678 after recovery. The pair is medium.

## Limitations

NumPy float64 on CPU, one batch size. This grid changes one FFN or the heads of one block. It does not re-time the both-blocks transformer frontier, and it does not use an 800-step recovery. A smaller site is not treated as a faster program until it is timed. The published transformer choice stays in `docs/report/transformer.md`.
