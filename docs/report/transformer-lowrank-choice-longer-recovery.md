# Transformer longer recovery after low-rank of the floor choice

After a second 400-step recovery, both factored floor-choice rows still miss the 0.8657 floor. This note times an 800-step recovery on those factored nets.

The specification is `docs/specs/transformer-lowrank-choice-longer-recovery.md`. The published transformer report, the 400-step post-factor recovery notes, and the earlier dual-kernel notes are unchanged. The floor is not lowered.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs.

The frozen transformer scored test accuracy 0.8744. The floor is 0.99 of that, 0.8657.

Recovery is 400 Adam steps after the prune. After factoring, the reference budget is 400 steps and the longer budget is 800 steps. The 800-step recovery starts from the factored net. Learning rate 0.001, batch 128, seed 0.

Latency times one batch of 64. 20 warmups discarded, 100 timed. Throughput is timed examples over the sum of timed durations.

## Results

| Config | Acc | Agree | FLOPs | Bytes | p50 ms | /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 1.0000 | 2477824 | 576592 | 22.251 | 2872.7 |
| ffn prune 30% + recover | 0.8688 | 0.9222 | 2147072 | 498160 | 17.109 | 3727.2 |
| ffn low-rank 0.5 of ffn prune 30% + recover | 0.8614 | 0.9050 | 2033920 | 472560 | 17.055 | 3739.5 |
| ffn low-rank 0.5 of ffn prune 30% + recover + recover | 0.8630 | 0.9133 | 2033920 | 472560 | 17.291 | 3688.2 |
| ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 | 0.8743 | 0.9192 | 2033920 | 472560 | 17.527 | 3648.5 |
| ffn low-rank 0.25 of ffn prune 30% + recover | 0.8137 | 0.8466 | 1698816 | 393200 | 16.700 | 3826.3 |
| ffn low-rank 0.25 of ffn prune 30% + recover + recover | 0.8639 | 0.9127 | 1698816 | 393200 | 16.873 | 3789.6 |
| ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 0.8683 | 0.9125 | 1698816 | 393200 | 17.072 | 3747.7 |

## Choice under the floor

**ffn low-rank 0.25 of ffn prune 30% + recover + recover 800**, accuracy 0.8683, throughput 3747.7 examples per second.

## Reading

ffn low-rank 0.5 of ffn prune 30% + recover + recover scored 0.8630 at 3688.2/s. The floor is 0.8657, so the row misses the floor.
ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 scored 0.8743 at 3648.5/s with 2033920 FLOPs and 472560 stored bytes. The floor is 0.8657, so the row clears the floor.
ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 raised accuracy from 0.8630 to 0.8743.
ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 stays slower than ffn prune 30% + recover at 3727.2/s in this run.
ffn low-rank 0.25 of ffn prune 30% + recover + recover scored 0.8639 at 3789.6/s. The floor is 0.8657, so the row misses the floor.
ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 scored 0.8683 at 3747.7/s with 1698816 FLOPs and 393200 stored bytes. The floor is 0.8657, so the row clears the floor.
ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 raised accuracy from 0.8639 to 0.8683.
ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 is faster than ffn prune 30% + recover at 3727.2/s in this run.
ffn prune 30% + recover scored 0.8688 at 3727.2/s.

## Limitations

NumPy float64 on CPU, one batch size. The longer budget is fixed at 800 steps and is not raised again if a row still misses. This run factors only the floor choice. The published transformer report and the 400-step post-factor recovery notes are separate measurements.
