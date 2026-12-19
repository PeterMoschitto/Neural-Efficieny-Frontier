# Transformer block-0 head plus block-0 FFN prune PyTorch runtime

The block-0 same-block rows were timed in NumPy. This note times the same six rows again with a float64 PyTorch forward, on the same machine and in the same process as a NumPy re-timing.

The specification is `docs/specs/transformer-block0-head-block0-ffn-runtime.md`. The NumPy block-0 same-block note and the earlier dual-kernel notes are unchanged.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. NumPy timed loop: BLAS threads openblas=1, openmp=1. PyTorch timed loop: torch threads=1.

The checkpoint re-scored at test accuracy 0.8744. The floor is 0.99 of that re-score, 0.8657. NumPy and PyTorch must agree on accuracy within 1e-12 for every row. A larger gap fails the run.

Recovery is 400 Adam steps. Latency times one batch of 64 test images. 20 warmup iterations are discarded and 100 iterations are kept. For each row NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.

## Results

| Config | Acc | FLOPs | Bytes | NumPy p50 ms | NumPy /s | Torch p50 ms | Torch /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 2477824 | 576592 | 22.019 | 2904.2 | 6.322 | 10120.5 |
| ffn prune 30% + recover | 0.8688 | 2147072 | 498160 | 16.936 | 3775.7 | 5.687 | 11228.2 |
| block 0 ffn prune 30% | 0.8529 | 2312448 | 537376 | 19.502 | 3254.3 | 6.356 | 10064.5 |
| block 0 head prune 1 + recover | 0.8644 | 2320064 | 543440 | 22.093 | 2894.4 | 6.386 | 10015.5 |
| block 0 head prune 1 + block 0 ffn prune 30% | 0.8079 | 2154688 | 504224 | 18.940 | 3376.3 | 5.776 | 11074.5 |
| block 0 head prune 1 + block 0 ffn prune 30% + recover | 0.8648 | 2154688 | 504224 | 19.183 | 3335.2 | 5.705 | 11209.3 |

## Choice under the floor

NumPy: **ffn prune 30% + recover**, accuracy 0.8688, throughput 3775.7 examples per second.

PyTorch: **ffn prune 30% + recover**, accuracy 0.8688, throughput 11228.2 examples per second.

Both runtimes pick **ffn prune 30% + recover**.

## Reading

block 0 head prune 1 + block 0 ffn prune 30% scored 0.8079. NumPy throughput was 3376.3; PyTorch throughput was 11074.5.
block 0 head prune 1 + block 0 ffn prune 30% + recover scored 0.8648. The floor is 0.8657, so the row still misses the floor. NumPy throughput was 3335.2; PyTorch throughput was 11209.3.
ffn prune 30% + recover scored 0.8688. NumPy throughput was 3775.7; PyTorch throughput was 11228.2.

## Limitations

This is float64 on CPU, one batch size, one thread per timed loop. NumPy reported BLAS threads openblas=1, openmp=1. PyTorch reported torch threads=1. A CUDA build of PyTorch may be installed and still unused. Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. This table covers the six block-0 same-block rows only.
