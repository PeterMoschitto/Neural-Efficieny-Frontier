# Transformer block-0 head recovery PyTorch runtime

The 800-step block-0 head recovery rows were timed in NumPy. This note times the same four rows again with a float64 PyTorch forward, on the same machine and in the same process as a NumPy re-timing.

The specification is `docs/specs/transformer-block0-head-recovery-runtime.md`. The NumPy block-0 head recovery note and the earlier dual-kernel notes are unchanged.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. NumPy timed loop: BLAS threads openblas=1, openmp=1. PyTorch timed loop: torch threads=1.

The checkpoint re-scored at test accuracy 0.8744. The floor is 0.99 of that re-score, 0.8657. NumPy and PyTorch must agree on accuracy within 1e-12 for every row. A larger gap fails the run.

Reference recovery is 400 Adam steps. The longer budget is 800 steps. Latency times one batch of 64 test images. 20 warmup iterations are discarded and 100 iterations are kept. For each row NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.

## Results

| Config | Acc | FLOPs | Bytes | NumPy p50 ms | NumPy /s | Torch p50 ms | Torch /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 2477824 | 576592 | 22.159 | 2886.8 | 6.561 | 9757.0 |
| ffn prune 30% + recover | 0.8688 | 2147072 | 498160 | 17.011 | 3760.5 | 5.755 | 11090.1 |
| block 0 head prune 1 + recover | 0.8644 | 2320064 | 543440 | 21.970 | 2912.2 | 6.158 | 10402.1 |
| block 0 head prune 1 + recover 800 | 0.8716 | 2320064 | 543440 | 22.448 | 2849.5 | 6.355 | 10056.3 |

## Choice under the floor

NumPy: **ffn prune 30% + recover**, accuracy 0.8688, throughput 3760.5 examples per second.

PyTorch: **ffn prune 30% + recover**, accuracy 0.8688, throughput 11090.1 examples per second.

Both runtimes pick **ffn prune 30% + recover**.

## Reading

block 0 head prune 1 + recover 800 scored 0.8716. The floor is 0.8657, so the row clears the floor. NumPy throughput was 2849.5; PyTorch throughput was 10056.3.
ffn prune 30% + recover scored 0.8688. NumPy throughput was 3760.5; PyTorch throughput was 11090.1.
block 0 head prune 1 + recover 800 clears the floor and stays slower than ffn prune 30% + recover on both kernels.
block 0 head prune 1 + recover scored 0.8644. NumPy throughput was 2912.2; PyTorch throughput was 10402.1.

## Limitations

This is float64 on CPU, one batch size, one thread per timed loop. NumPy reported BLAS threads openblas=1, openmp=1. PyTorch reported torch threads=1. A CUDA build of PyTorch may be installed and still unused. Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. This table covers the four block-0 head recovery rows only.
