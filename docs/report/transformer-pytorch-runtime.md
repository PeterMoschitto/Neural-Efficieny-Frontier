# Transformer PyTorch runtime path

The transformer grid was timed in NumPy. This note times the same networks again with a float64 PyTorch forward, on the same machine and in the same process as a NumPy re-timing.

The specification is `docs/specs/transformer-pytorch-combined-grid.md`. The earlier dual-kernel protocol is `docs/specs/transformer-pytorch-runtime.md`. The converted weights still come from the NumPy checkpoint. The question is which transformer speed conclusions survive a second kernel.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. NumPy timed loop: BLAS threads openblas=1, openmp=1. PyTorch timed loop: torch threads=1.

The checkpoint re-scored at test accuracy 0.8744. The floor is 0.99 of that re-score, 0.8657. NumPy and PyTorch must agree on accuracy within 1e-12 for every configuration. A larger gap fails the run.

Latency times one batch of 64 test images. 20 warmup iterations are discarded and 100 iterations are kept. For each configuration NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.

## Results

| Config | Acc | FLOPs | Bytes | NumPy p50 ms | NumPy /s | Torch p50 ms | Torch /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 2477824 | 576592 | 22.198 | 2880.8 | 6.456 | 9906.1 |
| int8 dequant | 0.8742 | 2477824 | 576592 | 22.251 | 2874.6 | 6.546 | 9777.0 |
| int8 scaled | 0.8742 | 2477824 | 99168 | 23.018 | 2779.5 | 7.149 | 8957.0 |
| ffn prune 10% | 0.8713 | 2373376 | 551824 | 20.524 | 3116.6 | 6.280 | 10183.6 |
| ffn prune 10% + recover | 0.8744 | 2373376 | 551824 | 20.350 | 3142.9 | 6.222 | 10273.3 |
| ffn prune 20% | 0.8628 | 2260224 | 524992 | 19.806 | 3286.5 | 6.068 | 10536.9 |
| ffn prune 20% + recover | 0.8729 | 2260224 | 524992 | 18.933 | 3374.3 | 5.963 | 10718.9 |
| ffn prune 30% | 0.8547 | 2147072 | 498160 | 17.088 | 3741.5 | 5.778 | 11059.9 |
| ffn prune 30% + recover | 0.8688 | 2147072 | 498160 | 17.052 | 3751.3 | 5.772 | 11088.7 |
| ffn low-rank 0.5 | 0.8612 | 2199296 | 512080 | 22.158 | 2887.8 | 6.528 | 9799.9 |
| ffn low-rank 0.5 + recover | 0.8667 | 2199296 | 512080 | 22.273 | 2873.1 | 6.517 | 9813.2 |
| ffn low-rank 0.25 | 0.7761 | 1781504 | 413264 | 22.236 | 2875.8 | 6.201 | 10318.4 |
| ffn low-rank 0.25 + recover | 0.8628 | 1781504 | 413264 | 21.735 | 2943.0 | 6.109 | 10478.2 |
| ffn prune 20% + low-rank 0.5 | 0.8530 | 2090496 | 486080 | 19.103 | 3288.2 | 6.181 | 10345.0 |
| ffn prune 20% + low-rank 0.5 + recover | 0.8658 | 2090496 | 486080 | 18.924 | 3380.7 | 5.856 | 10913.2 |
| int8 of ffn prune 20% + recover | 0.8730 | 2260224 | 524992 | 18.883 | 3386.2 | 5.944 | 10764.2 |
| int8 scaled of ffn prune 20% + recover | 0.8730 | 2260224 | 91968 | 19.394 | 3298.5 | 6.290 | 10154.4 |
| head prune 1 | 0.8138 | 2162304 | 510288 | 21.588 | 2962.2 | 5.686 | 11241.8 |
| head prune 1 + recover | 0.8626 | 2162304 | 510288 | 21.659 | 2953.6 | 5.682 | 11265.6 |
| head prune 2 | 0.5844 | 1846784 | 443984 | 20.508 | 3119.2 | 5.069 | 12634.1 |
| head prune 2 + recover | 0.8466 | 1846784 | 443984 | 21.436 | 2985.1 | 5.073 | 12602.9 |
| head prune 1 + ffn prune 30% | 0.7855 | 1831552 | 431856 | 16.447 | 3889.9 | 4.855 | 13151.8 |
| head prune 1 + ffn prune 30% + recover | 0.8626 | 1831552 | 431856 | 16.595 | 3856.2 | 4.891 | 13090.4 |
| head prune 2 + ffn prune 30% | 0.5174 | 1516032 | 365552 | 15.392 | 4154.3 | 4.201 | 15225.0 |
| head prune 2 + ffn prune 30% + recover | 0.8423 | 1516032 | 365552 | 16.202 | 3947.4 | 4.262 | 14994.1 |

## Choice under the floor

NumPy: **ffn prune 30% + recover**, accuracy 0.8688, throughput 3751.3 examples per second.

PyTorch: **ffn prune 30% + recover**, accuracy 0.8688, throughput 11088.7 examples per second.

Both runtimes pick **ffn prune 30% + recover**. The transformer speed winner is not a NumPy-only artifact on this machine.

## Reading

On NumPy, scaled INT8 stayed slower than the baseline: 2779.5 against 2880.8.
On PyTorch, scaled INT8 stayed slower than the baseline: 8957.0 against 9906.1.
Explicit half-rank FFN factors cut FLOPs from 2477824 to 2199296. NumPy throughput was 2873.1 against baseline 2880.8; PyTorch throughput was 9813.2 against baseline 9906.1.
Head prune 1 + recover scored 0.8626. The floor is 0.8657.
The fastest PyTorch row is head prune 2 + ffn prune 30% at 15225.0 examples per second, accuracy 0.5174. The floor is 0.8657.
Head prune 1 + ffn prune 30% + recover scored 0.8626. NumPy throughput was 3856.2; PyTorch throughput was 13090.4.
Head prune 2 + ffn prune 30% + recover scored 0.8423. NumPy throughput was 3947.4; PyTorch throughput was 14994.1.
NumPy throughput for its choice was 3751.3; PyTorch throughput for its choice was 11088.7.

## Limitations

This is float64 on CPU, one batch size, one thread per timed loop. NumPy reported BLAS threads openblas=1, openmp=1. PyTorch reported torch threads=1. A CUDA build of PyTorch may be installed and still unused. Scaled INT8 accumulates in float64; it does not claim an integer GEMM. Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. The NumPy transformer report and the MLP PyTorch-runtime note are separate measurements. This dual-kernel table includes the head-prune plus FFN-prune combination rows.
