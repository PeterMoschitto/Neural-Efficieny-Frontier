# Transformer INT8 of factored rows

INT8 of the dense recovered rows that clear the floor is already measured. This note quantizes the recovered factored nets whose published recovered accuracy already clears 0.8657. Each thin factor is quantized. The dequant path keeps the four FFN maps.

The specification is `docs/specs/transformer-int8-factored.md`. The published transformer report, the low-rank notes, and the earlier INT8 notes are unchanged. The floor is not lowered.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs.

The frozen transformer scored test accuracy 0.8744. The floor is 0.99 of that, 0.8657.

Each factored net is rebuilt with the recovery budget that first published its recovered accuracy. The 800-step post-factor rows recover 400 steps after the prune, then 800 steps after factoring. Learning rate 0.001, batch 128, seed 0. No recovery runs after quantization.

Latency times one batch of 64. 20 warmups discarded, 100 timed. Throughput is timed examples over the sum of timed durations.

## Results

| Config | Acc | Agree | FLOPs | Bytes | p50 ms | /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 1.0000 | 2477824 | 576592 | 22.372 | 2858.8 |
| ffn prune 30% + recover | 0.8688 | 0.9222 | 2147072 | 498160 | 17.073 | 3745.2 |
| ffn low-rank 0.5 + recover | 0.8667 | 0.9177 | 2199296 | 512080 | 22.456 | 2844.0 |
| int8 of ffn low-rank 0.5 + recover | 0.8660 | 0.9178 | 2199296 | 512080 | 22.381 | 2856.4 |
| int8 scaled of ffn low-rank 0.5 + recover | 0.8660 | 0.9178 | 2199296 | 93024 | 23.186 | 2758.2 |
| ffn prune 20% + low-rank 0.5 + recover | 0.8658 | 0.9186 | 2090496 | 486080 | 19.128 | 3335.2 |
| int8 of ffn prune 20% + low-rank 0.5 + recover | 0.8657 | 0.9186 | 2090496 | 486080 | 19.180 | 3322.0 |
| int8 scaled of ffn prune 20% + low-rank 0.5 + recover | 0.8657 | 0.9186 | 2090496 | 89024 | 19.783 | 3231.1 |
| ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 | 0.8743 | 0.9192 | 2033920 | 472560 | 17.507 | 3651.2 |
| int8 of ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 | 0.8742 | 0.9191 | 2033920 | 472560 | 17.484 | 3653.9 |
| int8 scaled of ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 | 0.8742 | 0.9191 | 2033920 | 86944 | 18.216 | 3510.5 |
| ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 0.8683 | 0.9125 | 1698816 | 393200 | 17.068 | 3748.4 |
| int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 0.8678 | 0.9126 | 1698816 | 393200 | 17.019 | 3756.6 |
| int8 scaled of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 0.8678 | 0.9126 | 1698816 | 76064 | 17.752 | 3603.3 |

## Choice under the floor

**int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800**, accuracy 0.8678, throughput 3756.6 examples per second.

## Reading

ffn low-rank 0.5 + recover scored 0.8667 at 2844.0/s. The floor is 0.8657, so the row clears the floor.
int8 of ffn low-rank 0.5 + recover scored 0.8660 at 2856.4/s with 512080 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 of ffn low-rank 0.5 + recover stays slower than ffn prune 30% + recover at 3745.2/s in this run.
int8 scaled of ffn low-rank 0.5 + recover scored 0.8660 at 2758.2/s with 93024 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 scaled of ffn low-rank 0.5 + recover stays slower than ffn prune 30% + recover at 3745.2/s in this run.
ffn prune 20% + low-rank 0.5 + recover scored 0.8658 at 3335.2/s. The floor is 0.8657, so the row clears the floor.
int8 of ffn prune 20% + low-rank 0.5 + recover scored 0.8657 at 3322.0/s with 486080 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 of ffn prune 20% + low-rank 0.5 + recover stays slower than ffn prune 30% + recover at 3745.2/s in this run.
int8 scaled of ffn prune 20% + low-rank 0.5 + recover scored 0.8657 at 3231.1/s with 89024 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 scaled of ffn prune 20% + low-rank 0.5 + recover stays slower than ffn prune 30% + recover at 3745.2/s in this run.
ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 scored 0.8743 at 3651.2/s. The floor is 0.8657, so the row clears the floor.
int8 of ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 scored 0.8742 at 3653.9/s with 472560 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 of ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 stays slower than ffn prune 30% + recover at 3745.2/s in this run.
int8 scaled of ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 scored 0.8742 at 3510.5/s with 86944 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 scaled of ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 stays slower than ffn prune 30% + recover at 3745.2/s in this run.
ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 scored 0.8683 at 3748.4/s. The floor is 0.8657, so the row clears the floor.
int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 scored 0.8678 at 3756.6/s with 393200 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 is faster than ffn prune 30% + recover at 3745.2/s in this run.
int8 scaled of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 scored 0.8678 at 3603.3/s with 76064 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 scaled of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 stays slower than ffn prune 30% + recover at 3745.2/s in this run.
ffn prune 30% + recover scored 0.8688 at 3745.2/s.

## Limitations

NumPy float64 on CPU, one batch size. Scaled INT8 accumulates in float64; it does not claim an integer GEMM. This run quantizes recovered factored nets that already clear the floor. The published transformer report and the earlier INT8 notes are separate measurements.
