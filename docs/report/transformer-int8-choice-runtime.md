# Transformer INT8 of the floor choice PyTorch runtime

The INT8-of-choice rows were timed in NumPy. This note times the same four rows again with a float64 PyTorch forward, on the same machine and in the same process as a NumPy re-timing.

The specification is `docs/specs/transformer-int8-choice-runtime.md`. The NumPy INT8-of-choice note and the earlier dual-kernel notes are unchanged.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. NumPy timed loop: BLAS threads openblas=1, openmp=1. PyTorch timed loop: torch threads=1.

The checkpoint re-scored at test accuracy 0.8744. The floor is 0.99 of that re-score, 0.8657. NumPy and PyTorch must agree on accuracy within 1e-12 for every row. A larger gap fails the run.

Recovery is 400 Adam steps before quantization. Latency times one batch of 64 test images. 20 warmup iterations are discarded and 100 iterations are kept. For each row NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.

## Results

| Config | Acc | FLOPs | Bytes | NumPy p50 ms | NumPy /s | Torch p50 ms | Torch /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 2477824 | 576592 | 23.644 | 2690.4 | 6.903 | 9212.1 |
| ffn prune 30% + recover | 0.8688 | 2147072 | 498160 | 18.249 | 3488.5 | 6.097 | 10494.7 |
| int8 of ffn prune 30% + recover | 0.8691 | 2147072 | 498160 | 18.239 | 3496.1 | 5.949 | 10794.6 |
| int8 scaled of ffn prune 30% + recover | 0.8691 | 2147072 | 88224 | 19.000 | 3362.0 | 6.614 | 9663.8 |

## Choice under the floor

NumPy: **int8 of ffn prune 30% + recover**, accuracy 0.8691, throughput 3496.1 examples per second.

PyTorch: **int8 of ffn prune 30% + recover**, accuracy 0.8691, throughput 10794.6 examples per second.

Both runtimes pick **int8 of ffn prune 30% + recover**.

## Reading

int8 of ffn prune 30% + recover scored 0.8691. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3496.1; PyTorch throughput was 10794.6.
int8 of ffn prune 30% + recover is faster than ffn prune 30% + recover on both kernels.
int8 scaled of ffn prune 30% + recover scored 0.8691. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3362.0; PyTorch throughput was 9663.8.
int8 scaled of ffn prune 30% + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
ffn prune 30% + recover scored 0.8688. NumPy throughput was 3488.5; PyTorch throughput was 10494.7.

## Limitations

This is float64 on CPU, one batch size, one thread per timed loop. NumPy reported BLAS threads openblas=1, openmp=1. PyTorch reported torch threads=1. A CUDA build of PyTorch may be installed and still unused. Scaled INT8 still multiplies float activations; it does not claim an integer GEMM. Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. This table covers the four INT8-of-choice rows only.
