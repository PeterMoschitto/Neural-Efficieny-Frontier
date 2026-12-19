# Transformer block-1 head plus block-1 FFN prune PyTorch runtime

The same-block rows were timed in NumPy. This note times the same six rows again with a float64 PyTorch forward, on the same machine and in the same process as a NumPy re-timing.

The specification is `docs/specs/transformer-block1-head-block1-ffn-runtime.md`. The NumPy same-block note and the earlier dual-kernel notes are unchanged.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. NumPy timed loop: BLAS threads openmp=1, openblas=1. PyTorch timed loop: torch threads=1.

The checkpoint re-scored at test accuracy 0.8744. The floor is 0.99 of that re-score, 0.8657. NumPy and PyTorch must agree on accuracy within 1e-12 for every row. A larger gap fails the run.

Recovery is 400 Adam steps. Latency times one batch of 64 test images. 20 warmup iterations are discarded and 100 iterations are kept. For each row NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.

## Results

| Config | Acc | FLOPs | Bytes | NumPy p50 ms | NumPy /s | Torch p50 ms | Torch /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 2477824 | 576592 | 22.029 | 2904.8 | 6.555 | 9768.6 |
| ffn prune 30% + recover | 0.8688 | 2147072 | 498160 | 17.089 | 3739.9 | 5.828 | 10991.7 |
| block 1 ffn prune 30% | 0.8744 | 2312448 | 537376 | 19.732 | 3242.8 | 6.130 | 10437.2 |
| block 1 head prune 1 + recover | 0.8678 | 2320064 | 543440 | 21.800 | 2935.1 | 6.312 | 10133.9 |
| block 1 head prune 1 + block 1 ffn prune 30% | 0.8542 | 2154688 | 504224 | 19.416 | 3294.9 | 5.905 | 10836.4 |
| block 1 head prune 1 + block 1 ffn prune 30% + recover | 0.8692 | 2154688 | 504224 | 19.551 | 3272.9 | 6.051 | 10613.1 |

## Choice under the floor

NumPy: **ffn prune 30% + recover**, accuracy 0.8688, throughput 3739.9 examples per second.

PyTorch: **ffn prune 30% + recover**, accuracy 0.8688, throughput 10991.7 examples per second.

Both runtimes pick **ffn prune 30% + recover**.

## Reading

block 1 head prune 1 + block 1 ffn prune 30% scored 0.8542. NumPy throughput was 3294.9; PyTorch throughput was 10836.4.
block 1 head prune 1 + block 1 ffn prune 30% + recover scored 0.8692. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3272.9; PyTorch throughput was 10613.1.
ffn prune 30% + recover scored 0.8688. NumPy throughput was 3739.9; PyTorch throughput was 10991.7.
block 1 head prune 1 + block 1 ffn prune 30% + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.

## Limitations

This is float64 on CPU, one batch size, one thread per timed loop. NumPy reported BLAS threads openmp=1, openblas=1. PyTorch reported torch threads=1. A CUDA build of PyTorch may be installed and still unused. Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. This table covers the six same-block rows only.
