# Transformer block-0 head plus block-1 FFN prune PyTorch runtime

The mixed-site rows were timed in NumPy. This note times the same six rows again with a float64 PyTorch forward, on the same machine and in the same process as a NumPy re-timing.

The specification is `docs/specs/transformer-block0-head-block1-ffn-runtime.md`. The NumPy mixed-site note and the earlier dual-kernel notes are unchanged.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. NumPy timed loop: BLAS threads openmp=1, openblas=1. PyTorch timed loop: torch threads=1.

The checkpoint re-scored at test accuracy 0.8744. The floor is 0.99 of that re-score, 0.8657. NumPy and PyTorch must agree on accuracy within 1e-12 for every row. A larger gap fails the run.

Recovery is 400 Adam steps. Latency times one batch of 64 test images. 20 warmup iterations are discarded and 100 iterations are kept. For each row NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.

## Results

| Config | Acc | FLOPs | Bytes | NumPy p50 ms | NumPy /s | Torch p50 ms | Torch /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 2477824 | 576592 | 22.266 | 2873.7 | 6.582 | 9718.2 |
| ffn prune 30% + recover | 0.8688 | 2147072 | 498160 | 17.064 | 3748.6 | 5.812 | 11012.8 |
| block 1 ffn prune 30% | 0.8744 | 2312448 | 537376 | 19.840 | 3213.5 | 6.011 | 10651.1 |
| block 0 head prune 1 + recover | 0.8644 | 2320064 | 543440 | 21.996 | 2906.6 | 6.040 | 10593.9 |
| block 0 head prune 1 + block 1 ffn prune 30% | 0.8277 | 2154688 | 504224 | 19.448 | 3288.1 | 5.631 | 11364.4 |
| block 0 head prune 1 + block 1 ffn prune 30% + recover | 0.8663 | 2154688 | 504224 | 19.976 | 3200.3 | 5.917 | 10677.4 |

## Choice under the floor

NumPy: **ffn prune 30% + recover**, accuracy 0.8688, throughput 3748.6 examples per second.

PyTorch: **ffn prune 30% + recover**, accuracy 0.8688, throughput 11012.8 examples per second.

Both runtimes pick **ffn prune 30% + recover**.

## Reading

block 0 head prune 1 + block 1 ffn prune 30% scored 0.8277. NumPy throughput was 3288.1; PyTorch throughput was 11364.4.
block 0 head prune 1 + block 1 ffn prune 30% + recover scored 0.8663. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3200.3; PyTorch throughput was 10677.4.
ffn prune 30% + recover scored 0.8688. NumPy throughput was 3748.6; PyTorch throughput was 11012.8.
block 0 head prune 1 + block 1 ffn prune 30% + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.

## Limitations

This is float64 on CPU, one batch size, one thread per timed loop. NumPy reported BLAS threads openmp=1, openblas=1. PyTorch reported torch threads=1. A CUDA build of PyTorch may be installed and still unused. Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. This table covers the six mixed-site rows only.
