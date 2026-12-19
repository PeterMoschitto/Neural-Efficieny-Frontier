# Transformer PyTorch runtime path

The transformer grid was timed in NumPy. This note times the same networks again with a float64 PyTorch forward, on the same machine and in the same process as a NumPy re-timing.

The specification is `docs/specs/transformer-pytorch-runtime.md`. The converted weights still come from the NumPy checkpoint. The question is which transformer speed conclusions survive a second kernel.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. NumPy timed loop: BLAS threads openblas=1, openmp=1. PyTorch timed loop: torch threads=1.

The checkpoint re-scored at test accuracy 0.8744. The floor is 0.99 of that re-score, 0.8657. NumPy and PyTorch must agree on accuracy within 1e-12 for every configuration. A larger gap fails the run.

Latency times one batch of 64 test images. 20 warmup iterations are discarded and 100 iterations are kept. For each configuration NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.

## Results

| Config | Acc | FLOPs | Bytes | NumPy p50 ms | NumPy /s | Torch p50 ms | Torch /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 2477824 | 576592 | 22.311 | 2865.0 | 6.818 | 9379.4 |
| int8 dequant | 0.8742 | 2477824 | 576592 | 22.096 | 2895.3 | 6.587 | 9709.5 |
| int8 scaled | 0.8742 | 2477824 | 99168 | 22.654 | 2823.1 | 6.909 | 9256.5 |
| ffn prune 10% | 0.8713 | 2373376 | 551824 | 20.451 | 3123.3 | 6.308 | 10140.7 |
| ffn prune 10% + recover | 0.8744 | 2373376 | 551824 | 20.330 | 3141.0 | 6.267 | 10152.2 |
| ffn prune 20% | 0.8628 | 2260224 | 524992 | 18.929 | 3380.0 | 6.121 | 10442.5 |
| ffn prune 20% + recover | 0.8729 | 2260224 | 524992 | 18.776 | 3405.9 | 5.883 | 10877.6 |
| ffn prune 30% | 0.8547 | 2147072 | 498160 | 17.148 | 3737.5 | 5.696 | 11175.3 |
| ffn prune 30% + recover | 0.8688 | 2147072 | 498160 | 16.966 | 3771.2 | 5.657 | 11306.9 |
| ffn low-rank 0.5 | 0.8612 | 2199296 | 512080 | 22.176 | 2885.8 | 6.712 | 9534.1 |
| ffn low-rank 0.5 + recover | 0.8667 | 2199296 | 512080 | 22.255 | 2875.6 | 6.612 | 9674.9 |
| ffn low-rank 0.25 | 0.7761 | 1781504 | 413264 | 22.079 | 2898.1 | 6.172 | 10364.5 |
| ffn low-rank 0.25 + recover | 0.8628 | 1781504 | 413264 | 21.700 | 2948.5 | 6.171 | 10355.2 |
| ffn prune 20% + low-rank 0.5 | 0.8530 | 2090496 | 486080 | 18.773 | 3406.8 | 5.965 | 10722.7 |
| ffn prune 20% + low-rank 0.5 + recover | 0.8658 | 2090496 | 486080 | 19.075 | 3349.0 | 6.095 | 10500.5 |
| int8 of ffn prune 20% + recover | 0.8730 | 2260224 | 524992 | 18.820 | 3400.0 | 5.838 | 10948.4 |
| int8 scaled of ffn prune 20% + recover | 0.8730 | 2260224 | 91968 | 19.354 | 3305.3 | 6.342 | 10080.8 |
| head prune 1 | 0.8138 | 2162304 | 510288 | 21.497 | 2974.8 | 5.719 | 11180.1 |
| head prune 1 + recover | 0.8626 | 2162304 | 510288 | 21.647 | 2954.6 | 5.813 | 11011.0 |
| head prune 2 | 0.5844 | 1846784 | 443984 | 20.471 | 3124.6 | 5.137 | 12461.1 |
| head prune 2 + recover | 0.8466 | 1846784 | 443984 | 21.314 | 3001.4 | 5.058 | 12650.3 |

## Choice under the floor

NumPy: **ffn prune 30% + recover**, accuracy 0.8688, throughput 3771.2 examples per second.

PyTorch: **ffn prune 30% + recover**, accuracy 0.8688, throughput 11306.9 examples per second.

Both runtimes pick **ffn prune 30% + recover**. The transformer speed winner is not a NumPy-only artifact on this machine.

## Reading

On NumPy, scaled INT8 stayed slower than the baseline: 2823.1 against 2865.0.
On PyTorch, scaled INT8 stayed slower than the baseline: 9256.5 against 9379.4.
Explicit half-rank FFN factors cut FLOPs from 2477824 to 2199296. NumPy throughput was 2875.6 against baseline 2865.0; PyTorch throughput was 9674.9 against baseline 9379.4.
Head prune 1 + recover scored 0.8626. The floor is 0.8657.
Head prune 2 + recover is the fastest PyTorch row at 12650.3 examples per second, and its accuracy 0.8466 stays under the floor. On NumPy that same row measured 3001.4.
NumPy throughput for its choice was 3771.2; PyTorch throughput for its choice was 11306.9.

## Limitations

This is float64 on CPU, one batch size, one thread per timed loop. NumPy reported BLAS threads openblas=1, openmp=1. PyTorch reported torch threads=1. A CUDA build of PyTorch may be installed and still unused. Scaled INT8 accumulates in float64; it does not claim an integer GEMM. Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. The NumPy transformer report and the MLP PyTorch-runtime note are separate measurements. This dual-kernel table is the grid before the head-prune plus FFN-prune combination rows.
