# Transformer low-rank of the floor choice PyTorch runtime

The low-rank-of-choice rows were timed in NumPy. This note times the same four rows again with a float64 PyTorch forward, on the same machine and in the same process as a NumPy re-timing.

The specification is `docs/specs/transformer-lowrank-choice-runtime.md`. The NumPy low-rank-of-choice note and the earlier dual-kernel notes are unchanged.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. NumPy timed loop: BLAS threads openblas=1, openmp=1. PyTorch timed loop: torch threads=1.

The checkpoint re-scored at test accuracy 0.8744. The floor is 0.99 of that re-score, 0.8657. NumPy and PyTorch must agree on accuracy within 1e-12 for every row. A larger gap fails the run.

Recovery is 400 Adam steps before factoring. Latency times one batch of 64 test images. 20 warmup iterations are discarded and 100 iterations are kept. For each row NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.

## Results

| Config | Acc | FLOPs | Bytes | NumPy p50 ms | NumPy /s | Torch p50 ms | Torch /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 2477824 | 576592 | 25.243 | 2526.0 | 7.209 | 8861.0 |
| ffn prune 30% + recover | 0.8688 | 2147072 | 498160 | 18.190 | 3511.8 | 5.978 | 10627.7 |
| ffn low-rank 0.5 of ffn prune 30% + recover | 0.8614 | 2033920 | 472560 | 18.822 | 3413.7 | 6.326 | 10095.0 |
| ffn low-rank 0.25 of ffn prune 30% + recover | 0.8137 | 1698816 | 393200 | 18.069 | 3512.5 | 6.194 | 10363.8 |

## Choice under the floor

NumPy: **ffn prune 30% + recover**, accuracy 0.8688, throughput 3511.8 examples per second.

PyTorch: **ffn prune 30% + recover**, accuracy 0.8688, throughput 10627.7 examples per second.

Both runtimes pick **ffn prune 30% + recover**.

## Reading

ffn low-rank 0.5 of ffn prune 30% + recover scored 0.8614. The floor is 0.8657, so the row misses the floor. NumPy throughput was 3413.7; PyTorch throughput was 10095.0.
ffn low-rank 0.25 of ffn prune 30% + recover scored 0.8137. The floor is 0.8657, so the row misses the floor. NumPy throughput was 3512.5; PyTorch throughput was 10363.8.
ffn prune 30% + recover scored 0.8688. NumPy throughput was 3511.8; PyTorch throughput was 10627.7.

## Limitations

This is float64 on CPU, one batch size, one thread per timed loop. NumPy reported BLAS threads openblas=1, openmp=1. PyTorch reported torch threads=1. A CUDA build of PyTorch may be installed and still unused. Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. This table covers the four low-rank-of-choice rows only. No recovery runs after factoring.
