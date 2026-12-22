# Transformer longer recovery after low-rank of the floor choice PyTorch runtime

The 800-step post-factor recovery rows were timed in NumPy. This note times the same eight rows again with a float64 PyTorch forward, on the same machine and in the same process as a NumPy re-timing.

The specification is `docs/specs/transformer-lowrank-choice-longer-recovery-runtime.md`. The NumPy longer post-factor recovery note and the earlier dual-kernel notes are unchanged.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. NumPy timed loop: BLAS threads openblas=1, openmp=1. PyTorch timed loop: torch threads=1.

The checkpoint re-scored at test accuracy 0.8744. The floor is 0.99 of that re-score, 0.8657. NumPy and PyTorch must agree on accuracy within 1e-12 for every row. A larger gap fails the run.

Recovery is 400 Adam steps after the prune. After factoring, the reference budget is 400 steps and the longer budget is 800 steps. The 800-step recovery starts from the factored net. Latency times one batch of 64 test images. 20 warmup iterations are discarded and 100 iterations are kept. For each row NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.

## Results

| Config | Acc | FLOPs | Bytes | NumPy p50 ms | NumPy /s | Torch p50 ms | Torch /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 2477824 | 576592 | 22.246 | 2873.0 | 6.487 | 9862.2 |
| ffn prune 30% + recover | 0.8688 | 2147072 | 498160 | 17.028 | 3751.2 | 5.728 | 11153.8 |
| ffn low-rank 0.5 of ffn prune 30% + recover | 0.8614 | 2033920 | 472560 | 16.960 | 3770.2 | 5.751 | 11100.4 |
| ffn low-rank 0.5 of ffn prune 30% + recover + recover | 0.8630 | 2033920 | 472560 | 17.200 | 3713.7 | 5.737 | 11125.5 |
| ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 | 0.8743 | 2033920 | 472560 | 17.453 | 3644.1 | 5.760 | 11100.0 |
| ffn low-rank 0.25 of ffn prune 30% + recover | 0.8137 | 1698816 | 393200 | 16.981 | 3763.1 | 5.838 | 10966.0 |
| ffn low-rank 0.25 of ffn prune 30% + recover + recover | 0.8639 | 1698816 | 393200 | 17.079 | 3742.6 | 5.855 | 10956.2 |
| ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 0.8683 | 1698816 | 393200 | 17.249 | 3705.8 | 5.852 | 10953.5 |

## Choice under the floor

NumPy: **ffn prune 30% + recover**, accuracy 0.8688, throughput 3751.2 examples per second.

PyTorch: **ffn prune 30% + recover**, accuracy 0.8688, throughput 11153.8 examples per second.

Both runtimes pick **ffn prune 30% + recover**.

## Reading

ffn low-rank 0.5 of ffn prune 30% + recover scored 0.8614. The floor is 0.8657, so the row misses the floor. NumPy throughput was 3770.2; PyTorch throughput was 11100.4.
ffn low-rank 0.5 of ffn prune 30% + recover + recover scored 0.8630. The floor is 0.8657, so the row misses the floor. NumPy throughput was 3713.7; PyTorch throughput was 11125.5.
ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 scored 0.8743. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3644.1; PyTorch throughput was 11100.0.
ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 clears the floor and stays slower than ffn prune 30% + recover on both kernels.
ffn low-rank 0.25 of ffn prune 30% + recover scored 0.8137. The floor is 0.8657, so the row misses the floor. NumPy throughput was 3763.1; PyTorch throughput was 10966.0.
ffn low-rank 0.25 of ffn prune 30% + recover + recover scored 0.8639. The floor is 0.8657, so the row misses the floor. NumPy throughput was 3742.6; PyTorch throughput was 10956.2.
ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 scored 0.8683. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3705.8; PyTorch throughput was 10953.5.
ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 clears the floor and stays slower than ffn prune 30% + recover on both kernels.
ffn prune 30% + recover scored 0.8688. NumPy throughput was 3751.2; PyTorch throughput was 11153.8.

## Limitations

This is float64 on CPU, one batch size, one thread per timed loop. NumPy reported BLAS threads openblas=1, openmp=1. PyTorch reported torch threads=1. A CUDA build of PyTorch may be installed and still unused. Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. This table covers the eight longer post-factor recovery rows only.
