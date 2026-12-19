# Transformer frontier

This note times a tiny Fashion-MNIST patch transformer and its conversions under the same quality-floor rule as version 1.

The architecture specification is `docs/specs/transformer.md`. Low-rank FFN rows follow `docs/specs/transformer-ffn-factors.md` (explicit thin factors). Scaled INT8 is `docs/specs/transformer-int8-scaled.md`. Head prune is `docs/specs/transformer-head-prune.md`. Quality is test accuracy relative to this transformer's own baseline, not the MLP's 0.8827.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. Timed loop: BLAS threads openblas=1.

The frozen transformer scored test accuracy 0.8744. The floor is 0.99 of that, 0.8657.

Latency times one batch of 64. 20 warmups discarded, 100 timed. Throughput is timed examples over the sum of timed durations.

## Results

| Config | Acc | Agree | FLOPs | Bytes | p50 ms | /s | Frontier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | 0.8744 | 1.0000 | 2477824 | 576592 | 22.250 | 2874.8 |  |
| int8 dequant | 0.8742 | 0.9986 | 2477824 | 576592 | 22.225 | 2878.7 |  |
| int8 scaled | 0.8742 | 0.9986 | 2477824 | 99168 | 22.888 | 2795.4 |  |
| ffn prune 10% | 0.8713 | 0.9763 | 2373376 | 551824 | 20.533 | 3115.3 |  |
| ffn prune 10% + recover | 0.8744 | 0.9256 | 2373376 | 551824 | 20.395 | 3136.2 | yes |
| ffn prune 20% | 0.8628 | 0.9533 | 2260224 | 524992 | 18.884 | 3385.5 |  |
| ffn prune 20% + recover | 0.8729 | 0.9244 | 2260224 | 524992 | 18.918 | 3376.6 | yes |
| ffn prune 30% | 0.8547 | 0.9303 | 2147072 | 498160 | 17.074 | 3746.2 |  |
| ffn prune 30% + recover | 0.8688 | 0.9222 | 2147072 | 498160 | 17.060 | 3749.2 | yes |
| ffn low-rank 0.5 | 0.8612 | 0.9403 | 2199296 | 512080 | 22.179 | 2884.8 |  |
| ffn low-rank 0.5 + recover | 0.8667 | 0.9177 | 2199296 | 512080 | 22.269 | 2870.4 |  |
| ffn low-rank 0.25 | 0.7761 | 0.8207 | 1781504 | 413264 | 22.238 | 2875.0 |  |
| ffn low-rank 0.25 + recover | 0.8628 | 0.9116 | 1781504 | 413264 | 21.840 | 2928.5 |  |
| ffn prune 20% + low-rank 0.5 | 0.8530 | 0.9199 | 2090496 | 486080 | 18.892 | 3383.1 |  |
| ffn prune 20% + low-rank 0.5 + recover | 0.8658 | 0.9186 | 2090496 | 486080 | 19.054 | 3356.5 |  |
| int8 of ffn prune 20% + recover | 0.8730 | 0.9241 | 2260224 | 524992 | 19.045 | 3358.8 | yes |
| int8 scaled of ffn prune 20% + recover | 0.8730 | 0.9241 | 2260224 | 91968 | 19.497 | 3280.1 |  |
| head prune 1 | 0.8138 | 0.8686 | 2162304 | 510288 | 21.571 | 2965.6 |  |
| head prune 1 + recover | 0.8626 | 0.9029 | 2162304 | 510288 | 21.644 | 2956.2 |  |
| head prune 2 | 0.5844 | 0.5981 | 1846784 | 443984 | 20.472 | 3124.7 |  |
| head prune 2 + recover | 0.8466 | 0.8864 | 1846784 | 443984 | 21.486 | 2976.2 |  |

## Choice under the floor

**ffn prune 30% + recover**, accuracy 0.8688, throughput 3749.2 examples per second.

## Reading

INT8 scaled stores int8 codes plus per-channel float scales. On this float64 NumPy CPU path it is an accounting and numerical check, not a latency win over dequant: both still multiply float activations. Explicit half-rank FFN factors cut theoretical FLOPs and bytes, but measured throughput stays near baseline. Dropping one head cuts FLOPs (2,477,824 → 2,162,304) but recovery stops at 0.8626, just under the 0.8657 floor, and throughput stays near 2,960/s. Dropping two heads recovers only to 0.8466. Structured FFN prune plus recovery remains the throughput winner under the floor.

## Limitations

Float64 NumPy on CPU, one batch size. Scaled INT8 accumulates in float64; it does not claim an integer GEMM. Low-rank FFN executes explicit thin factors with GELU only after the expand pair. Head prune keeps residual width 64 and head width 16. The MLP version-1 report is a separate measurement. The dual-kernel re-time of this grid is `docs/report/transformer-pytorch-runtime.md`.
