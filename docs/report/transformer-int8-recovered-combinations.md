# Transformer INT8 of recovered head and FFN combinations

INT8 of `ffn prune 30% + recover` is already measured. This note quantizes the other recovered head-and-FFN combinations whose published recovered accuracy already clears 0.8657.

The specification is `docs/specs/transformer-int8-recovered-combinations.md`. The published transformer report, the INT8-of-choice notes, and the earlier combination notes are unchanged. The floor is not lowered.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs.

The frozen transformer scored test accuracy 0.8744. The floor is 0.99 of that, 0.8657.

Each combination is recovered for its published budget before quantization: 400 Adam steps, or 800 where that longer budget is what cleared the floor. Learning rate 0.001, batch 128, seed 0. No recovery runs after quantization.

Latency times one batch of 64. 20 warmups discarded, 100 timed. Throughput is timed examples over the sum of timed durations.

## Results

| Config | Acc | Agree | FLOPs | Bytes | p50 ms | /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 1.0000 | 2477824 | 576592 | 22.184 | 2882.5 |
| ffn prune 30% + recover | 0.8688 | 0.9222 | 2147072 | 498160 | 16.979 | 3767.9 |
| head prune 1 + ffn prune 30% + recover 800 | 0.8678 | 0.9040 | 1831552 | 431856 | 16.636 | 3793.1 |
| int8 of head prune 1 + ffn prune 30% + recover 800 | 0.8685 | 0.9040 | 1831552 | 431856 | 16.692 | 3831.0 |
| int8 scaled of head prune 1 + ffn prune 30% + recover 800 | 0.8685 | 0.9040 | 1831552 | 78496 | 17.125 | 3735.0 |
| block 0 head prune 1 + block 1 ffn prune 30% + recover | 0.8663 | 0.9092 | 2154688 | 504224 | 19.562 | 3268.9 |
| int8 of block 0 head prune 1 + block 1 ffn prune 30% + recover | 0.8668 | 0.9087 | 2154688 | 504224 | 19.552 | 3271.2 |
| int8 scaled of block 0 head prune 1 + block 1 ffn prune 30% + recover | 0.8668 | 0.9087 | 2154688 | 88832 | 20.185 | 3166.5 |
| block 1 head prune 1 + block 1 ffn prune 30% + recover | 0.8692 | 0.9193 | 2154688 | 504224 | 19.591 | 3264.4 |
| int8 of block 1 head prune 1 + block 1 ffn prune 30% + recover | 0.8690 | 0.9190 | 2154688 | 504224 | 19.586 | 3263.0 |
| int8 scaled of block 1 head prune 1 + block 1 ffn prune 30% + recover | 0.8690 | 0.9190 | 2154688 | 88832 | 20.087 | 3184.2 |
| block 0 head prune 1 + block 0 ffn prune 30% + recover 800 | 0.8731 | 0.9078 | 2154688 | 504224 | 19.780 | 3232.4 |
| int8 of block 0 head prune 1 + block 0 ffn prune 30% + recover 800 | 0.8725 | 0.9080 | 2154688 | 504224 | 19.642 | 3250.1 |
| int8 scaled of block 0 head prune 1 + block 0 ffn prune 30% + recover 800 | 0.8725 | 0.9080 | 2154688 | 88832 | 20.116 | 3177.0 |
| block 1 head prune 1 + block 0 ffn prune 30% + recover 800 | 0.8738 | 0.9195 | 2154688 | 504224 | 19.394 | 3296.3 |
| int8 of block 1 head prune 1 + block 0 ffn prune 30% + recover 800 | 0.8742 | 0.9198 | 2154688 | 504224 | 19.225 | 3324.6 |
| int8 scaled of block 1 head prune 1 + block 0 ffn prune 30% + recover 800 | 0.8742 | 0.9198 | 2154688 | 88832 | 19.701 | 3244.4 |

## Choice under the floor

**int8 of head prune 1 + ffn prune 30% + recover 800**, accuracy 0.8685, throughput 3831.0 examples per second.

## Reading

head prune 1 + ffn prune 30% + recover 800 scored 0.8678 at 3793.1/s. The floor is 0.8657, so the row clears the floor.
int8 of head prune 1 + ffn prune 30% + recover 800 scored 0.8685 at 3831.0/s with 431856 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 of head prune 1 + ffn prune 30% + recover 800 is faster than ffn prune 30% + recover at 3767.9/s in this run.
int8 scaled of head prune 1 + ffn prune 30% + recover 800 scored 0.8685 at 3735.0/s with 78496 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 scaled of head prune 1 + ffn prune 30% + recover 800 stays slower than ffn prune 30% + recover at 3767.9/s in this run.
block 0 head prune 1 + block 1 ffn prune 30% + recover scored 0.8663 at 3268.9/s. The floor is 0.8657, so the row clears the floor.
int8 of block 0 head prune 1 + block 1 ffn prune 30% + recover scored 0.8668 at 3271.2/s with 504224 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 of block 0 head prune 1 + block 1 ffn prune 30% + recover stays slower than ffn prune 30% + recover at 3767.9/s in this run.
int8 scaled of block 0 head prune 1 + block 1 ffn prune 30% + recover scored 0.8668 at 3166.5/s with 88832 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 scaled of block 0 head prune 1 + block 1 ffn prune 30% + recover stays slower than ffn prune 30% + recover at 3767.9/s in this run.
block 1 head prune 1 + block 1 ffn prune 30% + recover scored 0.8692 at 3264.4/s. The floor is 0.8657, so the row clears the floor.
int8 of block 1 head prune 1 + block 1 ffn prune 30% + recover scored 0.8690 at 3263.0/s with 504224 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 of block 1 head prune 1 + block 1 ffn prune 30% + recover stays slower than ffn prune 30% + recover at 3767.9/s in this run.
int8 scaled of block 1 head prune 1 + block 1 ffn prune 30% + recover scored 0.8690 at 3184.2/s with 88832 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 scaled of block 1 head prune 1 + block 1 ffn prune 30% + recover stays slower than ffn prune 30% + recover at 3767.9/s in this run.
block 0 head prune 1 + block 0 ffn prune 30% + recover 800 scored 0.8731 at 3232.4/s. The floor is 0.8657, so the row clears the floor.
int8 of block 0 head prune 1 + block 0 ffn prune 30% + recover 800 scored 0.8725 at 3250.1/s with 504224 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 of block 0 head prune 1 + block 0 ffn prune 30% + recover 800 stays slower than ffn prune 30% + recover at 3767.9/s in this run.
int8 scaled of block 0 head prune 1 + block 0 ffn prune 30% + recover 800 scored 0.8725 at 3177.0/s with 88832 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 scaled of block 0 head prune 1 + block 0 ffn prune 30% + recover 800 stays slower than ffn prune 30% + recover at 3767.9/s in this run.
block 1 head prune 1 + block 0 ffn prune 30% + recover 800 scored 0.8738 at 3296.3/s. The floor is 0.8657, so the row clears the floor.
int8 of block 1 head prune 1 + block 0 ffn prune 30% + recover 800 scored 0.8742 at 3324.6/s with 504224 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 of block 1 head prune 1 + block 0 ffn prune 30% + recover 800 stays slower than ffn prune 30% + recover at 3767.9/s in this run.
int8 scaled of block 1 head prune 1 + block 0 ffn prune 30% + recover 800 scored 0.8742 at 3244.4/s with 88832 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 scaled of block 1 head prune 1 + block 0 ffn prune 30% + recover 800 stays slower than ffn prune 30% + recover at 3767.9/s in this run.
ffn prune 30% + recover scored 0.8688 at 3767.9/s.

## Limitations

NumPy float64 on CPU, one batch size. Scaled INT8 accumulates in float64; it does not claim an integer GEMM. This run quantizes dense recovered head-and-FFN combinations only. Factored nets stay out of this path. The published transformer report and the earlier INT8 notes are separate measurements.
