# Transformer sensitivity PyTorch runtime

The one-site sensitivity rows were timed in NumPy. This note scores and times the same 17 rows again with a float64 PyTorch forward, on the same machine and in the same process as a NumPy re-timing.

The specification is `docs/specs/transformer-sensitivity-runtime.md`. The NumPy sensitivity note and the frontier notes are unchanged.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. NumPy timed loop: BLAS threads openblas=1, openmp=1. PyTorch timed loop: torch threads=1.

The checkpoint re-scored at test accuracy 0.8744. The floor is 0.99 of that re-score, 0.8657. NumPy and PyTorch must agree on accuracy within 1e-12 for every row. A larger gap fails the run.

Recovery is 400 Adam steps. Latency times one batch of 64 test images. 20 warmup iterations are discarded and 100 iterations are kept. For each row NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.

A pair is **high** when the unrecovered row clears the floor, **medium** when only the recovered row does, and **low** when the recovered row still misses. Each runtime labels the pairs from its own accuracies.

## Results

| Config | Acc | FLOPs | Bytes | NumPy p50 ms | NumPy /s | Torch p50 ms | Torch /s | NumPy label | PyTorch label |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| baseline | 0.8744 | 2477824 | 576592 | 22.087 | 2894.0 | 6.622 | 9663.0 |  |  |
| block 0 ffn prune 10% | 0.8709 | 2425600 | 564208 | 21.573 | 2970.0 | 6.379 | 10017.9 | high | high |
| block 0 ffn prune 10% + recover | 0.8728 | 2425600 | 564208 | 21.064 | 3035.1 | 6.380 | 10003.5 | high | high |
| block 0 ffn prune 20% | 0.8640 | 2369024 | 550792 | 20.490 | 3121.9 | 6.429 | 9952.3 | medium | medium |
| block 0 ffn prune 20% + recover | 0.8727 | 2369024 | 550792 | 20.293 | 3151.3 | 6.200 | 10302.3 | medium | medium |
| block 0 ffn prune 30% | 0.8529 | 2312448 | 537376 | 19.393 | 3295.9 | 6.148 | 10388.2 | medium | medium |
| block 0 ffn prune 30% + recover | 0.8691 | 2312448 | 537376 | 19.429 | 3292.8 | 6.151 | 10398.6 | medium | medium |
| block 1 ffn prune 10% | 0.8748 | 2425600 | 564208 | 21.376 | 2974.3 | 6.376 | 9956.4 | high | high |
| block 1 ffn prune 10% + recover | 0.8721 | 2425600 | 564208 | 21.355 | 2991.9 | 6.524 | 9810.3 | high | high |
| block 1 ffn prune 20% | 0.8747 | 2369024 | 550792 | 20.689 | 3088.9 | 6.262 | 10195.9 | high | high |
| block 1 ffn prune 20% + recover | 0.8742 | 2369024 | 550792 | 20.477 | 3123.0 | 6.188 | 10321.6 | high | high |
| block 1 ffn prune 30% | 0.8744 | 2312448 | 537376 | 19.802 | 3227.0 | 6.214 | 10293.4 | high | high |
| block 1 ffn prune 30% + recover | 0.8722 | 2312448 | 537376 | 19.725 | 3241.1 | 6.075 | 10551.1 | high | high |
| block 0 head prune 1 | 0.8275 | 2320064 | 543440 | 21.983 | 2907.7 | 6.397 | 10006.3 | low | low |
| block 0 head prune 1 + recover | 0.8644 | 2320064 | 543440 | 22.140 | 2883.4 | 6.268 | 10191.4 | low | low |
| block 1 head prune 1 | 0.8516 | 2320064 | 543440 | 22.058 | 2896.4 | 6.298 | 10150.6 | medium | medium |
| block 1 head prune 1 + recover | 0.8678 | 2320064 | 543440 | 21.844 | 2926.2 | 6.240 | 10231.5 | medium | medium |

## Labels

NumPy and PyTorch assign the same labels as the published sensitivity note.

## Reading

block 1 ffn prune 30% scored 0.8744 and 0.8722 after recovery. The floor is 0.8657. NumPy labels the pair high; PyTorch labels it high. NumPy throughput was 3227.0; PyTorch throughput was 10293.4.
block 0 ffn prune 30% scored 0.8529 and 0.8691 after recovery. The floor is 0.8657. NumPy labels the pair medium; PyTorch labels it medium. NumPy throughput was 3295.9; PyTorch throughput was 10388.2.
block 0 head prune 1 scored 0.8275 and 0.8644 after recovery. The floor is 0.8657. NumPy labels the pair low; PyTorch labels it low. NumPy throughput was 2907.7; PyTorch throughput was 10006.3.
block 1 head prune 1 scored 0.8516 and 0.8678 after recovery. The floor is 0.8657. NumPy labels the pair medium; PyTorch labels it medium. NumPy throughput was 2896.4; PyTorch throughput was 10150.6.
These labels do not replace the published transformer choice in docs/report/transformer.md.

## Limitations

This is float64 on CPU, one batch size, one thread per timed loop. NumPy reported BLAS threads openblas=1, openmp=1. PyTorch reported torch threads=1. A CUDA build of PyTorch may be installed and still unused. Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. This table covers the 17 sensitivity rows only. It does not replace the transformer frontier choice.
