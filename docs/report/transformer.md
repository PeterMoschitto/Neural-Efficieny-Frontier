# Transformer frontier

This note times a tiny Fashion-MNIST patch transformer and its conversions under the same quality-floor rule as version 1.

The architecture specification is `docs/specs/transformer.md`. Low-rank FFN rows follow `docs/specs/transformer-ffn-factors.md` (explicit thin factors). Scaled INT8 is `docs/specs/transformer-int8-scaled.md`. Head prune is `docs/specs/transformer-head-prune.md`. Head prune combined with FFN prune is `docs/specs/transformer-head-ffn-prune.md`. Quality is test accuracy relative to this transformer's own baseline, not the MLP's 0.8827.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. Timed loop: BLAS threads openblas=1.

The frozen transformer scored test accuracy 0.8744. The floor is 0.99 of that, 0.8657.

Latency times one batch of 64. 20 warmups discarded, 100 timed. Throughput is timed examples over the sum of timed durations.

## Results

| Config | Acc | Agree | FLOPs | Bytes | p50 ms | /s | Frontier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | 0.8744 | 1.0000 | 2477824 | 576592 | 22.327 | 2862.2 |  |
| int8 dequant | 0.8742 | 0.9986 | 2477824 | 576592 | 22.289 | 2870.6 |  |
| int8 scaled | 0.8742 | 0.9986 | 2477824 | 99168 | 22.763 | 2811.2 |  |
| ffn prune 10% | 0.8713 | 0.9763 | 2373376 | 551824 | 20.557 | 3110.9 |  |
| ffn prune 10% + recover | 0.8744 | 0.9256 | 2373376 | 551824 | 20.399 | 3134.3 | yes |
| ffn prune 20% | 0.8628 | 0.9533 | 2260224 | 524992 | 18.868 | 3389.0 |  |
| ffn prune 20% + recover | 0.8729 | 0.9244 | 2260224 | 524992 | 18.923 | 3379.4 | yes |
| ffn prune 30% | 0.8547 | 0.9303 | 2147072 | 498160 | 17.088 | 3745.1 |  |
| ffn prune 30% + recover | 0.8688 | 0.9222 | 2147072 | 498160 | 17.068 | 3746.5 | yes |
| ffn low-rank 0.5 | 0.8612 | 0.9403 | 2199296 | 512080 | 22.100 | 2894.4 |  |
| ffn low-rank 0.5 + recover | 0.8667 | 0.9177 | 2199296 | 512080 | 22.228 | 2877.3 |  |
| ffn low-rank 0.25 | 0.7761 | 0.8207 | 1781504 | 413264 | 22.215 | 2879.5 |  |
| ffn low-rank 0.25 + recover | 0.8628 | 0.9116 | 1781504 | 413264 | 21.841 | 2928.5 |  |
| ffn prune 20% + low-rank 0.5 | 0.8530 | 0.9199 | 2090496 | 486080 | 18.881 | 3387.8 |  |
| ffn prune 20% + low-rank 0.5 + recover | 0.8658 | 0.9186 | 2090496 | 486080 | 19.054 | 3354.7 |  |
| int8 of ffn prune 20% + recover | 0.8730 | 0.9241 | 2260224 | 524992 | 18.936 | 3378.2 | yes |
| int8 scaled of ffn prune 20% + recover | 0.8730 | 0.9241 | 2260224 | 91968 | 19.398 | 3298.2 |  |
| head prune 1 | 0.8138 | 0.8686 | 2162304 | 510288 | 21.631 | 2950.7 |  |
| head prune 1 + recover | 0.8626 | 0.9029 | 2162304 | 510288 | 21.667 | 2952.0 |  |
| head prune 2 | 0.5844 | 0.5981 | 1846784 | 443984 | 20.507 | 3118.8 |  |
| head prune 2 + recover | 0.8466 | 0.8864 | 1846784 | 443984 | 21.405 | 2987.3 |  |
| head prune 1 + ffn prune 30% | 0.7855 | 0.8273 | 1831552 | 431856 | 16.514 | 3871.9 |  |
| head prune 1 + ffn prune 30% + recover | 0.8626 | 0.9025 | 1831552 | 431856 | 16.594 | 3852.4 | yes |
| head prune 2 + ffn prune 30% | 0.5174 | 0.5234 | 1516032 | 365552 | 15.508 | 4107.5 | yes |
| head prune 2 + ffn prune 30% + recover | 0.8423 | 0.8794 | 1516032 | 365552 | 16.276 | 3920.9 | yes |

## Choice under the floor

**ffn prune 30% + recover**, accuracy 0.8688, throughput 3746.5 examples per second.

## Reading

INT8 scaled stores int8 codes plus per-channel float scales. On this float64 NumPy CPU path it is an accounting and numerical check, not a latency win over dequant: both still multiply float activations. Explicit half-rank FFN factors cut theoretical FLOPs and bytes, but measured throughput stays near baseline. Dropping one head and recovering stops at 0.8626, just under the 0.8657 floor. Combining that head drop with FFN prune 30% is faster after recovery (3,852.4/s) and lands at the same 0.8626, still under the floor. Combining two dropped heads with FFN prune 30% recovers only to 0.8423. Structured FFN prune plus recovery remains the throughput winner under the floor.

## Limitations

Float64 NumPy on CPU, one batch size. Scaled INT8 accumulates in float64; it does not claim an integer GEMM. Low-rank FFN executes explicit thin factors with GELU only after the expand pair. Head prune keeps residual width 64 and head width 16. The MLP version-1 report is a separate measurement. The dual-kernel note `docs/report/transformer-pytorch-runtime.md` times this same grid, including the combination rows.
