# Transformer frontier

This note times a tiny Fashion-MNIST patch transformer and its conversions under the same quality-floor rule as version 1.

The architecture specification is `docs/specs/transformer.md`. Low-rank FFN rows follow `docs/specs/transformer-ffn-factors.md`: explicit thin factors, not reconstructed dense maps. Quality is test accuracy relative to this transformer's own baseline, not the MLP's 0.8827.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. Timed loop: BLAS threads openblas=1.

The frozen transformer scored test accuracy 0.8744. The floor is 0.99 of that, 0.8657.

Latency times one batch of 64. 20 warmups discarded, 100 timed. Throughput is timed examples over the sum of timed durations.

## Results

| Config | Acc | Agree | FLOPs | Bytes | p50 ms | /s | Frontier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | 0.8744 | 1.0000 | 2477824 | 576592 | 22.268 | 2873.3 |  |
| int8 dequant | 0.8742 | 0.9986 | 2477824 | 576592 | 22.632 | 2623.4 |  |
| ffn prune 10% | 0.8713 | 0.9763 | 2373376 | 551824 | 20.875 | 3056.5 |  |
| ffn prune 10% + recover | 0.8744 | 0.9256 | 2373376 | 551824 | 20.624 | 3082.2 | yes |
| ffn prune 20% | 0.8628 | 0.9533 | 2260224 | 524992 | 19.089 | 3332.5 |  |
| ffn prune 20% + recover | 0.8729 | 0.9244 | 2260224 | 524992 | 19.057 | 3348.2 | yes |
| ffn prune 30% | 0.8547 | 0.9303 | 2147072 | 498160 | 17.284 | 3700.5 |  |
| ffn prune 30% + recover | 0.8688 | 0.9222 | 2147072 | 498160 | 17.198 | 3700.9 | yes |
| ffn low-rank 0.5 | 0.8612 | 0.9403 | 2199296 | 512080 | 22.497 | 2840.4 |  |
| ffn low-rank 0.5 + recover | 0.8667 | 0.9177 | 2199296 | 512080 | 22.557 | 2832.4 |  |
| ffn low-rank 0.25 | 0.7761 | 0.8207 | 1781504 | 413264 | 22.409 | 2848.8 |  |
| ffn low-rank 0.25 + recover | 0.8628 | 0.9116 | 1781504 | 413264 | 21.993 | 2905.0 |  |
| ffn prune 20% + low-rank 0.5 | 0.8530 | 0.9199 | 2090496 | 486080 | 19.484 | 3202.9 |  |
| ffn prune 20% + low-rank 0.5 + recover | 0.8658 | 0.9186 | 2090496 | 486080 | 19.240 | 3299.3 |  |
| int8 of ffn prune 20% + recover | 0.8730 | 0.9241 | 2260224 | 524992 | 19.762 | 3230.2 | yes |

## Choice under the floor

**ffn prune 30% + recover**, accuracy 0.8688, throughput 3700.9 examples per second.

## Reading

Structured FFN prune still wins under the floor once recovery is allowed. Explicit half-rank factors cut theoretical FLOPs (2,478,824 → 2,199,296) and stored bytes, and with recovery they clear the floor at accuracy 0.8667, but measured throughput stays near the baseline (~2,830/s against 2,873/s). Quarter-rank cuts FLOPs further and still does not beat prune on this NumPy CPU path. Fewer matmul FLOPs are not the same as a faster program when the work splits into more, thinner kernels.

## Limitations

Float64 NumPy on CPU, one batch size. INT8 is dequant-only in this grid. Low-rank FFN executes explicit thin factors with GELU only after the expand pair. The MLP version-1 report is a separate measurement.
