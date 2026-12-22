# Transformer INT8 of the floor choice

The published transformer grid chooses `ffn prune 30% + recover` under the 0.8657 floor. That grid timed INT8 of a prune-20% recovered net. This note times INT8 of the floor choice itself.

The specification is `docs/specs/transformer-int8-choice.md`. The published transformer report and the earlier INT8 notes are unchanged. The floor is not lowered.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs.

The frozen transformer scored test accuracy 0.8744. The floor is 0.99 of that, 0.8657.

Recovery is 400 Adam steps before quantization. Learning rate 0.001, batch 128, seed 0. No recovery runs after quantization.

Latency times one batch of 64. 20 warmups discarded, 100 timed. Throughput is timed examples over the sum of timed durations.

## Results

| Config | Acc | Agree | FLOPs | Bytes | p50 ms | /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 1.0000 | 2477824 | 576592 | 24.328 | 2625.8 |
| ffn prune 30% + recover | 0.8688 | 0.9222 | 2147072 | 498160 | 18.693 | 3417.8 |
| int8 of ffn prune 30% + recover | 0.8691 | 0.9218 | 2147072 | 498160 | 18.089 | 3540.1 |
| int8 scaled of ffn prune 30% + recover | 0.8691 | 0.9218 | 2147072 | 88224 | 17.848 | 3579.0 |

## Choice under the floor

**int8 scaled of ffn prune 30% + recover**, accuracy 0.8691, throughput 3579.0 examples per second.

## Reading

int8 of ffn prune 30% + recover scored 0.8691 at 3540.1/s with 498160 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 of ffn prune 30% + recover is faster than ffn prune 30% + recover at 3417.8/s in this run.
int8 scaled of ffn prune 30% + recover scored 0.8691 at 3579.0/s with 88224 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 scaled of ffn prune 30% + recover is faster than ffn prune 30% + recover at 3417.8/s in this run.
ffn prune 30% + recover scored 0.8688 at 3417.8/s.

## Limitations

NumPy float64 on CPU, one batch size. Scaled INT8 accumulates in float64; it does not claim an integer GEMM. This run quantizes only the floor choice. The published transformer report and the earlier INT8 notes are separate measurements.
