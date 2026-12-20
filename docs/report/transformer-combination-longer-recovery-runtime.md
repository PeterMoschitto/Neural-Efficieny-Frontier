# Transformer combination longer recovery PyTorch runtime

The 800-step combination recovery rows were timed in NumPy. This note times the same six rows again with a float64 PyTorch forward, on the same machine and in the same process as a NumPy re-timing.

The specification is `docs/specs/transformer-combination-longer-recovery-runtime.md`. The NumPy combination longer-recovery note and the earlier dual-kernel notes are unchanged.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. NumPy timed loop: BLAS threads openblas=1, openmp=1. PyTorch timed loop: torch threads=1.

The checkpoint re-scored at test accuracy 0.8744. The floor is 0.99 of that re-score, 0.8657. NumPy and PyTorch must agree on accuracy within 1e-12 for every row. A larger gap fails the run.

Reference recovery is 400 Adam steps. The longer budget is 800 steps. Latency times one batch of 64 test images. 20 warmup iterations are discarded and 100 iterations are kept. For each row NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.

## Results

| Config | Acc | FLOPs | Bytes | NumPy p50 ms | NumPy /s | Torch p50 ms | Torch /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 2477824 | 576592 | 22.362 | 2861.2 | 6.650 | 9629.5 |
| ffn prune 30% + recover | 0.8688 | 2147072 | 498160 | 17.092 | 3741.2 | 5.794 | 11038.5 |
| block 0 head prune 1 + block 0 ffn prune 30% + recover | 0.8648 | 2154688 | 504224 | 19.276 | 3318.5 | 5.682 | 11260.0 |
| block 0 head prune 1 + block 0 ffn prune 30% + recover 800 | 0.8731 | 2154688 | 504224 | 19.711 | 3241.7 | 5.806 | 11019.1 |
| block 1 head prune 1 + block 0 ffn prune 30% + recover | 0.8642 | 2154688 | 504224 | 19.105 | 3349.0 | 5.622 | 11383.5 |
| block 1 head prune 1 + block 0 ffn prune 30% + recover 800 | 0.8738 | 2154688 | 504224 | 19.419 | 3293.9 | 5.895 | 10854.7 |

## Choice under the floor

NumPy: **ffn prune 30% + recover**, accuracy 0.8688, throughput 3741.2 examples per second.

PyTorch: **ffn prune 30% + recover**, accuracy 0.8688, throughput 11038.5 examples per second.

Both runtimes pick **ffn prune 30% + recover**.

## Reading

block 0 head prune 1 + block 0 ffn prune 30% + recover 800 scored 0.8731. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3241.7; PyTorch throughput was 11019.1.
block 0 head prune 1 + block 0 ffn prune 30% + recover 800 clears the floor and stays slower than ffn prune 30% + recover on both kernels.
block 0 head prune 1 + block 0 ffn prune 30% + recover scored 0.8648. NumPy throughput was 3318.5; PyTorch throughput was 11260.0.
block 1 head prune 1 + block 0 ffn prune 30% + recover 800 scored 0.8738. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3293.9; PyTorch throughput was 10854.7.
block 1 head prune 1 + block 0 ffn prune 30% + recover 800 clears the floor and stays slower than ffn prune 30% + recover on both kernels.
block 1 head prune 1 + block 0 ffn prune 30% + recover scored 0.8642. NumPy throughput was 3349.0; PyTorch throughput was 11383.5.
ffn prune 30% + recover scored 0.8688. NumPy throughput was 3741.2; PyTorch throughput was 11038.5.

## Limitations

This is float64 on CPU, one batch size, one thread per timed loop. NumPy reported BLAS threads openblas=1, openmp=1. PyTorch reported torch threads=1. A CUDA build of PyTorch may be installed and still unused. Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. This table covers the six combination longer-recovery rows only.
