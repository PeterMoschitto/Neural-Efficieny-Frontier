# Transformer recovery after low-rank of the floor choice

The low-rank-of-choice notes timed explicit FFN factors of `ffn prune 30% + recover` with no recovery after factoring. Both fractions missed the 0.8657 floor. This note times a second 400-step recovery on those factored nets.

The specification is `docs/specs/transformer-lowrank-choice-recovery.md`. The published transformer report, the low-rank-of-choice notes, and the earlier dual-kernel notes are unchanged. The floor is not lowered.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs.

The frozen transformer scored test accuracy 0.8744. The floor is 0.99 of that, 0.8657.

Recovery is 400 Adam steps after the prune, then another 400 Adam steps after factoring. Learning rate 0.001, batch 128, seed 0.

Latency times one batch of 64. 20 warmups discarded, 100 timed. Throughput is timed examples over the sum of timed durations.

## Results

| Config | Acc | Agree | FLOPs | Bytes | p50 ms | /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 1.0000 | 2477824 | 576592 | 22.315 | 2865.9 |
| ffn prune 30% + recover | 0.8688 | 0.9222 | 2147072 | 498160 | 17.029 | 3754.6 |
| ffn low-rank 0.5 of ffn prune 30% + recover | 0.8614 | 0.9050 | 2033920 | 472560 | 17.025 | 3753.1 |
| ffn low-rank 0.5 of ffn prune 30% + recover + recover | 0.8630 | 0.9133 | 2033920 | 472560 | 17.272 | 3702.2 |
| ffn low-rank 0.25 of ffn prune 30% + recover | 0.8137 | 0.8466 | 1698816 | 393200 | 16.712 | 3825.9 |
| ffn low-rank 0.25 of ffn prune 30% + recover + recover | 0.8639 | 0.9127 | 1698816 | 393200 | 16.724 | 3820.4 |

## Choice under the floor

**ffn prune 30% + recover**, accuracy 0.8688, throughput 3754.6 examples per second.

## Reading

ffn low-rank 0.5 of ffn prune 30% + recover scored 0.8614 at 3753.1/s. The floor is 0.8657, so the row misses the floor.
ffn low-rank 0.5 of ffn prune 30% + recover + recover scored 0.8630 at 3702.2/s with 2033920 FLOPs and 472560 stored bytes. The floor is 0.8657, so the row misses the floor.
ffn low-rank 0.5 of ffn prune 30% + recover + recover raised accuracy from 0.8614 to 0.8630.
ffn low-rank 0.25 of ffn prune 30% + recover scored 0.8137 at 3825.9/s. The floor is 0.8657, so the row misses the floor.
ffn low-rank 0.25 of ffn prune 30% + recover + recover scored 0.8639 at 3820.4/s with 1698816 FLOPs and 393200 stored bytes. The floor is 0.8657, so the row misses the floor.
ffn low-rank 0.25 of ffn prune 30% + recover + recover raised accuracy from 0.8137 to 0.8639.
ffn prune 30% + recover scored 0.8688 at 3754.6/s.

## Limitations

NumPy float64 on CPU, one batch size. The second recovery is the same 400-step budget as the first. This run factors only the floor choice. The published transformer report and the earlier low-rank notes are separate measurements.
