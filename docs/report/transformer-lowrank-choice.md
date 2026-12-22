# Transformer low-rank of the floor choice

The published transformer grid chooses `ffn prune 30% + recover` under the 0.8657 floor. That grid timed explicit FFN factors on the dense baseline and on a prune-20% net. This note times explicit factors of the floor choice itself.

The specification is `docs/specs/transformer-lowrank-choice.md`. The published transformer report and the earlier low-rank notes are unchanged. The floor is not lowered.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs.

The frozen transformer scored test accuracy 0.8744. The floor is 0.99 of that, 0.8657.

Recovery is 400 Adam steps before factoring. Learning rate 0.001, batch 128, seed 0. No recovery runs after factoring.

Latency times one batch of 64. 20 warmups discarded, 100 timed. Throughput is timed examples over the sum of timed durations.

## Results

| Config | Acc | Agree | FLOPs | Bytes | p50 ms | /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 1.0000 | 2477824 | 576592 | 23.271 | 2744.3 |
| ffn prune 30% + recover | 0.8688 | 0.9222 | 2147072 | 498160 | 20.138 | 3164.8 |
| ffn low-rank 0.5 of ffn prune 30% + recover | 0.8614 | 0.9050 | 2033920 | 472560 | 17.137 | 3729.3 |
| ffn low-rank 0.25 of ffn prune 30% + recover | 0.8137 | 0.8466 | 1698816 | 393200 | 17.450 | 3659.2 |

## Choice under the floor

**ffn prune 30% + recover**, accuracy 0.8688, throughput 3164.8 examples per second.

## Reading

ffn low-rank 0.5 of ffn prune 30% + recover scored 0.8614 at 3729.3/s with 2033920 FLOPs and 472560 stored bytes. The floor is 0.8657, so the row misses the floor.
ffn low-rank 0.25 of ffn prune 30% + recover scored 0.8137 at 3659.2/s with 1698816 FLOPs and 393200 stored bytes. The floor is 0.8657, so the row misses the floor.
ffn prune 30% + recover scored 0.8688 at 3164.8/s.

## Limitations

NumPy float64 on CPU, one batch size. Factors come from truncated SVD of the recovered float weights; this run does not recover after factoring. This run factors only the floor choice. The published transformer report and the earlier low-rank notes are separate measurements.
