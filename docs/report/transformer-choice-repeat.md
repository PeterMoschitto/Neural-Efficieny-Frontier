# Transformer choice repeat timing

The synthesis note timed seven rows once each in a fixed order and chose `int8 of head prune 1 + ffn prune 30% + recover 800`. This note times the same rows over repeated rounds in a balanced order.

The specification is `docs/specs/transformer-choice-repeat.md`. The synthesis note and the earlier notes are unchanged.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. NumPy timed loop: BLAS threads openblas=1, openmp=1. PyTorch timed loop: torch threads=1.

The checkpoint re-scored at test accuracy 0.8744. The floor is 0.99 of that re-score, 0.8657. Each row was rebuilt once and scored once. NumPy and PyTorch agreed on accuracy within 1e-12.

14 rounds follow a Williams balanced order, so each row takes each position equally often and each ordered pair of rows is adjacent equally often. The runtime timed first alternates between rounds. Each timing uses one batch of 64 test images, 20 discarded warmups, and 100 kept iterations. CUDA is not used.

Differences are paired within a round. The interval is a 95% percentile bootstrap of the median paired ratio, from 10,000 resamples. A row is distinguishably faster when the whole interval is above zero.

## Conclusion

NumPy top group: `int8 of head prune 1 + ffn prune 30% + recover 800`; `head prune 1 + ffn prune 30% + recover 800`. PyTorch top group: `head prune 1 + ffn prune 30% + recover 800`. Rows in both top groups: `head prune 1 + ffn prune 30% + recover 800`. This note does not confirm a single transformer choice.

## NumPy

| Config | Acc | Median /s | Middle half /s | Range /s | Rounds fastest |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 2880.4 | 2879.6 to 2903.7 | 2869.8 to 2909.1 | 0 of 14 |
| ffn prune 30% + recover | 0.8688 | 3761.7 | 3752.6 to 3791.1 | 3628.3 to 3798.2 | 0 of 14 |
| int8 of ffn prune 30% + recover | 0.8691 | 3758.9 | 3754.7 to 3791.1 | 3739.4 to 3794.0 | 0 of 14 |
| head prune 1 + ffn prune 30% + recover 800 | 0.8678 | 3842.3 | 3836.1 to 3862.9 | 3834.8 to 3866.6 | 4 of 14 |
| int8 of head prune 1 + ffn prune 30% + recover 800 | 0.8685 | 3850.5 | 3838.3 to 3864.2 | 3834.8 to 3871.6 | 10 of 14 |
| ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 0.8683 | 3769.9 | 3764.8 to 3801.4 | 3698.2 to 3806.6 | 0 of 14 |
| int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 0.8678 | 3766.6 | 3761.8 to 3798.6 | 3746.0 to 3804.2 | 0 of 14 |

Leader by median: **int8 of head prune 1 + ffn prune 30% + recover 800**.

| Leader against | Median difference | 95% interval | Rounds leader faster | Verdict |
| --- | ---: | ---: | ---: | --- |
| head prune 1 + ffn prune 30% + recover 800 | +0.06% | -0.02% to +0.14% | 10 of 14 | not distinguished |
| ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | +1.86% | +1.69% to +1.99% | 14 of 14 | leader faster |
| int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | +1.95% | +1.78% to +2.04% | 14 of 14 | leader faster |
| ffn prune 30% + recover | +2.12% | +1.98% to +2.28% | 14 of 14 | leader faster |
| int8 of ffn prune 30% + recover | +2.11% | +2.01% to +2.23% | 14 of 14 | leader faster |
| baseline | +33.28% | +33.14% to +33.39% | 14 of 14 | leader faster |

| INT8 row against its float row | Median difference | 95% interval | Rounds INT8 faster | Verdict |
| --- | ---: | ---: | ---: | --- |
| ffn prune 30% + recover | -0.01% | -0.04% to +0.09% | 6 of 14 | not distinguished |
| head prune 1 + ffn prune 30% + recover 800 | +0.06% | -0.02% to +0.14% | 10 of 14 | not distinguished |
| ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | -0.08% | -0.14% to +0.03% | 4 of 14 | not distinguished |

## PyTorch

| Config | Acc | Median /s | Middle half /s | Range /s | Rounds fastest |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 9398.7 | 9360.6 to 9679.1 | 9184.7 to 9751.0 | 0 of 14 |
| ffn prune 30% + recover | 0.8688 | 10777.6 | 10730.2 to 11114.6 | 8710.6 to 11163.5 | 0 of 14 |
| int8 of ffn prune 30% + recover | 0.8691 | 10761.3 | 10726.7 to 11119.3 | 10712.5 to 11148.0 | 0 of 14 |
| head prune 1 + ffn prune 30% + recover 800 | 0.8678 | 12601.8 | 12373.5 to 12804.1 | 12344.3 to 12923.5 | 11 of 14 |
| int8 of head prune 1 + ffn prune 30% + recover 800 | 0.8685 | 12457.6 | 12372.4 to 12780.3 | 12354.0 to 12824.3 | 3 of 14 |
| ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 0.8683 | 11056.8 | 11026.1 to 11438.1 | 11004.6 to 11504.7 | 0 of 14 |
| int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 0.8678 | 11090.5 | 11038.1 to 11466.7 | 11029.0 to 11501.5 | 0 of 14 |

Leader by median: **head prune 1 + ffn prune 30% + recover 800**.

| Leader against | Median difference | 95% interval | Rounds leader faster | Verdict |
| --- | ---: | ---: | ---: | --- |
| int8 of head prune 1 + ffn prune 30% + recover 800 | +0.07% | +0.02% to +0.23% | 11 of 14 | leader faster |
| int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | +11.96% | +11.65% to +12.11% | 14 of 14 | leader faster |
| ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | +12.05% | +11.88% to +12.22% | 14 of 14 | leader faster |
| ffn prune 30% + recover | +15.16% | +15.09% to +16.39% | 14 of 14 | leader faster |
| int8 of ffn prune 30% + recover | +15.24% | +15.12% to +15.52% | 14 of 14 | leader faster |
| baseline | +32.20% | +32.05% to +32.30% | 14 of 14 | leader faster |

| INT8 row against its float row | Median difference | 95% interval | Rounds INT8 faster | Verdict |
| --- | ---: | ---: | ---: | --- |
| ffn prune 30% + recover | -0.04% | -0.19% to +0.17% | 6 of 14 | not distinguished |
| head prune 1 + ffn prune 30% + recover 800 | -0.07% | -0.23% to -0.02% | 3 of 14 | float faster |
| ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | +0.11% | +0.03% to +0.19% | 11 of 14 | INT8 faster |

## Limitations

This is float64 on one CPU, one batch size, one thread per timed loop, and one process. The rounds measure timing noise on this machine. They do not cover other hardware or other training seeds. The leader is picked from the same rounds that are used to compare it, and the intervals are not adjusted for the number of comparisons. A row that is not distinguished from the leader may still differ by less than this run can resolve. This table covers the seven synthesis rows only.
