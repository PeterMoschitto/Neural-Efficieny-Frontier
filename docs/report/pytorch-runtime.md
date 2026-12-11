# PyTorch runtime path

Version 1 timed every conversion in NumPy. This note times the same networks again with a dense PyTorch matmul, on the same machine and in the same process as a NumPy re-timing.

The specification is `docs/specs/pytorch-runtime.md`. The converted weights still come from the NumPy checkpoint. The question is which version-1 speed conclusions survive a second kernel.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. NumPy timed loop: BLAS threads openblas=1, openmp=1. PyTorch timed loop: torch threads=1.

The checkpoint re-scored at test accuracy 0.8827. The floor is 0.99 of that re-score, 0.8739. NumPy and PyTorch must agree on accuracy within 1e-12 for every configuration. A larger gap fails the run.

Latency times one batch of 64 test images. 20 warmup iterations are discarded and 100 iterations are kept. For each configuration NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.

## Results

| Config | Acc | FLOPs | Bytes | NumPy p50 ms | NumPy /s | Torch p50 ms | Torch /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8827 | 218368 | 875088 | 0.239 | 263007.4 | 0.169 | 348728.7 |
| int8 dequant | 0.8825 | 218368 | 112416 | 0.240 | 262830.0 | 0.170 | 366000.6 |
| int8 scaled | 0.8825 | 218368 | 112416 | 0.270 | 232433.3 | 0.207 | 302432.8 |
| prune 10% | 0.8783 | 196504 | 787488 | 0.227 | 275876.6 | 0.161 | 389555.2 |
| prune 10% + recover | 0.8841 | 196504 | 787488 | 0.248 | 219470.7 | 0.161 | 313154.2 |
| prune 20% | 0.8515 | 173256 | 694344 | 0.216 | 291884.8 | 0.144 | 439180.3 |
| prune 20% + recover | 0.8853 | 173256 | 694344 | 0.215 | 293995.6 | 0.143 | 443629.7 |
| prune 30% | 0.8013 | 150120 | 601640 | 0.182 | 346553.1 | 0.130 | 481443.9 |
| prune 30% + recover | 0.8819 | 150120 | 601640 | 0.181 | 345846.8 | 0.130 | 486165.4 |
| low-rank 0.5 | 0.5635 | 129764 | 521480 | 0.168 | 375115.1 | 0.127 | 484411.2 |
| low-rank 0.5 + recover | 0.8469 | 129764 | 521480 | 0.174 | 361891.0 | 0.132 | 473299.5 |
| low-rank 0.25 | 0.4293 | 64808 | 261248 | 0.109 | 576453.3 | 0.087 | 725102.5 |
| low-rank 0.25 + recover | 0.6953 | 64808 | 261248 | 0.113 | 551987.3 | 0.091 | 686991.4 |
| prune 20% + low-rank 0.5 | 0.5712 | 99154 | 398592 | 0.157 | 329446.1 | 0.119 | 530211.8 |
| prune 20% + low-rank 0.5 + recover | 0.8429 | 99154 | 398592 | 0.162 | 392218.1 | 0.121 | 521497.1 |
| int8 of prune 20% + recover | 0.8853 | 173256 | 89268 | 0.216 | 290633.4 | 0.143 | 440255.7 |
| int8 of low-rank 0.5 + recover | 0.8468 | 129764 | 69730 | 0.176 | 356922.5 | 0.132 | 471343.3 |

## Choice under the floor

NumPy: **prune 30% + recover**, accuracy 0.8819, throughput 345846.8 examples per second.

PyTorch: **prune 30% + recover**, accuracy 0.8819, throughput 486165.4 examples per second.

Both runtimes pick **prune 30% + recover**. The version-1 speed winner is not a NumPy-only artifact on this machine.

## Reading

On NumPy, scaled INT8 stayed slower than the baseline: 232433 against 263007.
On PyTorch, scaled INT8 stayed slower than the baseline: 302433 against 348729.
NumPy throughput for its choice was 345846.8; PyTorch throughput for its choice was 486165.4.

## Limitations

This is float64 on CPU, one batch size, one thread per timed loop. NumPy reported BLAS threads openblas=1, openmp=1. PyTorch reported torch threads=1. A CUDA build of PyTorch may be installed and still unused. Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. The version-1 report and the layer-sensitivity note are separate measurements.
