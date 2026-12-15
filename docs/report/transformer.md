# Transformer frontier

This note times a tiny Fashion-MNIST patch transformer and its conversions under the same quality-floor rule as version 1.

The specification is `docs/specs/transformer.md`. Quality is test accuracy relative to this transformer's own baseline, not the MLP's 0.8827.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. Timed loop: BLAS threads openblas=1.

The frozen transformer scored test accuracy 0.8744. The floor is 0.99 of that, 0.8657.

Latency times one batch of 64. 20 warmups discarded, 100 timed. Throughput is timed examples over the sum of timed durations.

## Results

| Config | Acc | Agree | FLOPs | Bytes | p50 ms | /s | Frontier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | 0.8744 | 1.0000 | 2477824 | 576592 | 22.298 | 2866.9 |  |
| int8 dequant | 0.8742 | 0.9986 | 2477824 | 576592 | 22.280 | 2869.5 |  |
| ffn prune 10% | 0.8713 | 0.9763 | 2373376 | 551824 | 20.525 | 3114.4 |  |
| ffn prune 10% + recover | 0.8744 | 0.9256 | 2373376 | 551824 | 20.373 | 3139.1 | yes |
| ffn prune 20% | 0.8628 | 0.9533 | 2260224 | 524992 | 18.792 | 3401.0 |  |
| ffn prune 20% + recover | 0.8729 | 0.9244 | 2260224 | 524992 | 18.834 | 3393.6 | yes |
| ffn prune 30% | 0.8547 | 0.9303 | 2147072 | 498160 | 16.983 | 3764.2 | yes |
| ffn prune 30% + recover | 0.8688 | 0.9222 | 2147072 | 498160 | 17.081 | 3743.0 | yes |
| ffn low-rank 0.5 | 0.8612 | 0.9403 | 2477824 | 576592 | 22.251 | 2873.2 |  |
| ffn low-rank 0.5 + recover | 0.8639 | 0.9212 | 2477824 | 576592 | 22.392 | 2854.6 |  |
| ffn low-rank 0.25 | 0.7761 | 0.8207 | 2477824 | 576592 | 22.687 | 2818.8 |  |
| ffn low-rank 0.25 + recover | 0.8637 | 0.9158 | 2477824 | 576592 | 22.670 | 2821.5 |  |
| ffn prune 20% + low-rank 0.5 | 0.8530 | 0.9199 | 2260224 | 524992 | 18.895 | 3385.4 |  |
| ffn prune 20% + low-rank 0.5 + recover | 0.8664 | 0.9184 | 2260224 | 524992 | 19.062 | 3352.3 |  |
| int8 of ffn prune 20% + recover | 0.8730 | 0.9241 | 2260224 | 524992 | 18.994 | 3322.8 | yes |

## Choice under the floor

**ffn prune 30% + recover**, accuracy 0.8688, throughput 3743.0 examples per second.

## Reading

The same pattern as the MLP shows up again: structured FFN prune plus a short recovery is the fastest row that still clears 99% of the transformer's own baseline. INT8 dequant keeps accuracy and does not win on this NumPy CPU path. Truncated-SVD FFN reconstructions that stay dense in the forward graph do not reduce measured latency.

## Limitations

Float64 NumPy on CPU, one batch size. INT8 is dequant-only in this grid. Low-rank FFN stores reconstructed dense matrices at truncated rank, so theoretical FLOPs and latency stay near the baseline until explicit thin factors land. The MLP version-1 report is a separate measurement.
