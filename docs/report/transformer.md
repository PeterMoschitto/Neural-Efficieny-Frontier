# Transformer frontier

This note times a tiny Fashion-MNIST patch transformer and its conversions under the same quality-floor rule as version 1.

The base specification is `docs/specs/transformer.md`. Scaled INT8 is `docs/specs/transformer-int8-scaled.md`. Quality is test accuracy relative to this transformer's own baseline, not the MLP's 0.8827.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. Timed loop: BLAS threads openblas=1.

The frozen transformer scored test accuracy 0.8744. The floor is 0.99 of that, 0.8657.

Latency times one batch of 64. 20 warmups discarded, 100 timed. Throughput is timed examples over the sum of timed durations.

## Results

| Config | Acc | Agree | FLOPs | Bytes | p50 ms | /s | Frontier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | 0.8744 | 1.0000 | 2477824 | 576592 | 22.483 | 2842.0 |  |
| int8 dequant | 0.8742 | 0.9986 | 2477824 | 576592 | 22.296 | 2865.9 |  |
| int8 scaled | 0.8742 | 0.9986 | 2477824 | 99168 | 23.203 | 2754.2 |  |
| ffn prune 10% | 0.8713 | 0.9763 | 2373376 | 551824 | 20.600 | 3102.3 |  |
| ffn prune 10% + recover | 0.8744 | 0.9256 | 2373376 | 551824 | 20.433 | 3125.2 | yes |
| ffn prune 20% | 0.8628 | 0.9533 | 2260224 | 524992 | 18.945 | 3372.3 |  |
| ffn prune 20% + recover | 0.8729 | 0.9244 | 2260224 | 524992 | 19.179 | 3333.3 |  |
| ffn prune 30% | 0.8547 | 0.9303 | 2147072 | 498160 | 17.290 | 3694.8 |  |
| ffn prune 30% + recover | 0.8688 | 0.9222 | 2147072 | 498160 | 17.232 | 3710.4 | yes |
| ffn low-rank 0.5 | 0.8612 | 0.9403 | 2477824 | 576592 | 22.210 | 2876.5 |  |
| ffn low-rank 0.5 + recover | 0.8639 | 0.9212 | 2477824 | 576592 | 22.510 | 2825.7 |  |
| ffn low-rank 0.25 | 0.7761 | 0.8207 | 2477824 | 576592 | 22.625 | 2824.8 |  |
| ffn low-rank 0.25 + recover | 0.8637 | 0.9158 | 2477824 | 576592 | 22.793 | 2804.4 |  |
| ffn prune 20% + low-rank 0.5 | 0.8530 | 0.9199 | 2260224 | 524992 | 18.817 | 3393.7 |  |
| ffn prune 20% + low-rank 0.5 + recover | 0.8664 | 0.9184 | 2260224 | 524992 | 18.959 | 3369.7 |  |
| int8 of ffn prune 20% + recover | 0.8730 | 0.9241 | 2260224 | 524992 | 18.930 | 3374.7 | yes |
| int8 scaled of ffn prune 20% + recover | 0.8730 | 0.9241 | 2260224 | 91968 | 19.535 | 3269.1 |  |

## Choice under the floor

**ffn prune 30% + recover**, accuracy 0.8688, throughput 3710.4 examples per second.

## Reading

INT8 scaled stores int8 codes plus per-channel float scales. On this float64 NumPy CPU path it is an accounting and numerical check, not a latency win over dequant: both still multiply float activations. Structured FFN prune plus recovery remains the usual throughput winner under the floor.

## Limitations

Float64 NumPy on CPU, one batch size. Scaled INT8 accumulates in float64; it does not claim an integer GEMM. Low-rank FFN stores reconstructed dense matrices at truncated rank. The MLP version-1 report is a separate measurement.
