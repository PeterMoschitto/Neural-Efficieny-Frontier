# Transformer recovery after low-rank of the floor choice PyTorch runtime

The post-factor recovery rows were timed in NumPy. This note times the same six rows again with a float64 PyTorch forward, on the same machine and in the same process as a NumPy re-timing.

The specification is `docs/specs/transformer-lowrank-choice-recovery-runtime.md`. The NumPy post-factor recovery note and the earlier dual-kernel notes are unchanged.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. NumPy timed loop: BLAS threads openmp=1, openblas=1. PyTorch timed loop: torch threads=1.

The checkpoint re-scored at test accuracy 0.8744. The floor is 0.99 of that re-score, 0.8657. NumPy and PyTorch must agree on accuracy within 1e-12 for every row. A larger gap fails the run.

Recovery is 400 Adam steps after the prune, then another 400 Adam steps after factoring. Latency times one batch of 64 test images. 20 warmup iterations are discarded and 100 iterations are kept. For each row NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.

## Results

| Config | Acc | FLOPs | Bytes | NumPy p50 ms | NumPy /s | Torch p50 ms | Torch /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 2477824 | 576592 | 22.092 | 2890.1 | 6.440 | 9924.8 |
| ffn prune 30% + recover | 0.8688 | 2147072 | 498160 | 16.863 | 3789.6 | 5.589 | 11434.0 |
| ffn low-rank 0.5 of ffn prune 30% + recover | 0.8614 | 2033920 | 472560 | 16.807 | 3805.2 | 5.653 | 11261.9 |
| ffn low-rank 0.5 of ffn prune 30% + recover + recover | 0.8630 | 2033920 | 472560 | 17.212 | 3715.6 | 5.855 | 10896.9 |
| ffn low-rank 0.25 of ffn prune 30% + recover | 0.8137 | 1698816 | 393200 | 16.761 | 3808.0 | 5.702 | 11192.5 |
| ffn low-rank 0.25 of ffn prune 30% + recover + recover | 0.8639 | 1698816 | 393200 | 16.709 | 3823.9 | 5.537 | 11526.2 |

## Choice under the floor

NumPy: **ffn prune 30% + recover**, accuracy 0.8688, throughput 3789.6 examples per second.

PyTorch: **ffn prune 30% + recover**, accuracy 0.8688, throughput 11434.0 examples per second.

Both runtimes pick **ffn prune 30% + recover**.

## Reading

ffn low-rank 0.5 of ffn prune 30% + recover scored 0.8614. The floor is 0.8657, so the row misses the floor. NumPy throughput was 3805.2; PyTorch throughput was 11261.9.
ffn low-rank 0.5 of ffn prune 30% + recover + recover scored 0.8630. The floor is 0.8657, so the row misses the floor. NumPy throughput was 3715.6; PyTorch throughput was 10896.9.
ffn low-rank 0.25 of ffn prune 30% + recover scored 0.8137. The floor is 0.8657, so the row misses the floor. NumPy throughput was 3808.0; PyTorch throughput was 11192.5.
ffn low-rank 0.25 of ffn prune 30% + recover + recover scored 0.8639. The floor is 0.8657, so the row misses the floor. NumPy throughput was 3823.9; PyTorch throughput was 11526.2.
ffn prune 30% + recover scored 0.8688. NumPy throughput was 3789.6; PyTorch throughput was 11434.0.

## Limitations

This is float64 on CPU, one batch size, one thread per timed loop. NumPy reported BLAS threads openmp=1, openblas=1. PyTorch reported torch threads=1. A CUDA build of PyTorch may be installed and still unused. Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. This table covers the six post-factor recovery rows only. The second recovery is the same 400-step budget as the first.
