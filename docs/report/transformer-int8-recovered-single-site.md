# Transformer INT8 of recovered single-site rows

INT8 of the floor choice and of the recovered head-and-FFN combinations is already measured. This note quantizes the recovered one-site rows whose published recovered accuracy already clears 0.8657, plus the two 800-step head recoveries that first cleared a miss.

The specification is `docs/specs/transformer-int8-recovered-single-site.md`. The published transformer report, the sensitivity notes, the INT8-of-choice notes, and the INT8 recovered-combination notes are unchanged. The floor is not lowered.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs.

The frozen transformer scored test accuracy 0.8744. The floor is 0.99 of that, 0.8657.

Each recovered net is recovered for its published budget before quantization: 400 Adam steps, or 800 where that longer budget is what cleared the floor. Learning rate 0.001, batch 128, seed 0. No recovery runs after quantization.

Latency times one batch of 64. 20 warmups discarded, 100 timed. Throughput is timed examples over the sum of timed durations.

## Results

| Config | Acc | Agree | FLOPs | Bytes | p50 ms | /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 1.0000 | 2477824 | 576592 | 22.231 | 2874.5 |
| ffn prune 30% + recover | 0.8688 | 0.9222 | 2147072 | 498160 | 17.004 | 3756.4 |
| block 0 ffn prune 10% + recover | 0.8728 | 0.9253 | 2425600 | 564208 | 21.242 | 3007.8 |
| int8 of block 0 ffn prune 10% + recover | 0.8728 | 0.9248 | 2425600 | 564208 | 21.101 | 3030.7 |
| int8 scaled of block 0 ffn prune 10% + recover | 0.8728 | 0.9248 | 2425600 | 97440 | 21.870 | 2921.9 |
| block 0 ffn prune 20% + recover | 0.8727 | 0.9221 | 2369024 | 550792 | 20.309 | 3148.4 |
| int8 of block 0 ffn prune 20% + recover | 0.8727 | 0.9223 | 2369024 | 550792 | 20.273 | 3151.8 |
| int8 scaled of block 0 ffn prune 20% + recover | 0.8727 | 0.9223 | 2369024 | 95568 | 20.916 | 3057.6 |
| block 0 ffn prune 30% + recover | 0.8691 | 0.9197 | 2312448 | 537376 | 19.325 | 3309.8 |
| int8 of block 0 ffn prune 30% + recover | 0.8689 | 0.9199 | 2312448 | 537376 | 19.319 | 3308.4 |
| int8 scaled of block 0 ffn prune 30% + recover | 0.8689 | 0.9199 | 2312448 | 93696 | 19.998 | 3198.0 |
| block 1 ffn prune 10% + recover | 0.8721 | 0.9243 | 2425600 | 564208 | 21.181 | 3019.5 |
| int8 of block 1 ffn prune 10% + recover | 0.8715 | 0.9240 | 2425600 | 564208 | 21.220 | 3013.3 |
| int8 scaled of block 1 ffn prune 10% + recover | 0.8715 | 0.9240 | 2425600 | 97440 | 21.891 | 2922.1 |
| block 1 ffn prune 20% + recover | 0.8742 | 0.9244 | 2369024 | 550792 | 20.496 | 3120.8 |
| int8 of block 1 ffn prune 20% + recover | 0.8739 | 0.9247 | 2369024 | 550792 | 20.493 | 3120.1 |
| int8 scaled of block 1 ffn prune 20% + recover | 0.8739 | 0.9247 | 2369024 | 95568 | 21.432 | 2978.5 |
| block 1 ffn prune 30% + recover | 0.8722 | 0.9238 | 2312448 | 537376 | 19.821 | 3223.9 |
| int8 of block 1 ffn prune 30% + recover | 0.8720 | 0.9225 | 2312448 | 537376 | 19.838 | 3205.5 |
| int8 scaled of block 1 ffn prune 30% + recover | 0.8720 | 0.9225 | 2312448 | 93696 | 20.521 | 3116.3 |
| block 1 head prune 1 + recover | 0.8678 | 0.9140 | 2320064 | 543440 | 21.954 | 2908.8 |
| int8 of block 1 head prune 1 + recover | 0.8681 | 0.9138 | 2320064 | 543440 | 21.820 | 2929.6 |
| int8 scaled of block 1 head prune 1 + recover | 0.8681 | 0.9138 | 2320064 | 94304 | 22.865 | 2791.8 |
| block 0 head prune 1 + recover 800 | 0.8716 | 0.9084 | 2320064 | 543440 | 22.367 | 2836.8 |
| int8 of block 0 head prune 1 + recover 800 | 0.8719 | 0.9090 | 2320064 | 543440 | 22.286 | 2869.9 |
| int8 scaled of block 0 head prune 1 + recover 800 | 0.8719 | 0.9090 | 2320064 | 94304 | 22.929 | 2787.3 |
| head prune 1 + recover 800 | 0.8714 | 0.9079 | 2162304 | 510288 | 21.945 | 2911.1 |
| int8 of head prune 1 + recover 800 | 0.8708 | 0.9070 | 2162304 | 510288 | 21.951 | 2910.8 |
| int8 scaled of head prune 1 + recover 800 | 0.8708 | 0.9070 | 2162304 | 89440 | 22.515 | 2840.4 |

## Choice under the floor

**ffn prune 30% + recover**, accuracy 0.8688, throughput 3756.4 examples per second.

## Reading

block 0 ffn prune 10% + recover scored 0.8728 at 3007.8/s. The floor is 0.8657, so the row clears the floor.
int8 of block 0 ffn prune 10% + recover scored 0.8728 at 3030.7/s with 564208 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 of block 0 ffn prune 10% + recover stays slower than ffn prune 30% + recover at 3756.4/s in this run.
int8 scaled of block 0 ffn prune 10% + recover scored 0.8728 at 2921.9/s with 97440 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 scaled of block 0 ffn prune 10% + recover stays slower than ffn prune 30% + recover at 3756.4/s in this run.
block 0 ffn prune 20% + recover scored 0.8727 at 3148.4/s. The floor is 0.8657, so the row clears the floor.
int8 of block 0 ffn prune 20% + recover scored 0.8727 at 3151.8/s with 550792 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 of block 0 ffn prune 20% + recover stays slower than ffn prune 30% + recover at 3756.4/s in this run.
int8 scaled of block 0 ffn prune 20% + recover scored 0.8727 at 3057.6/s with 95568 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 scaled of block 0 ffn prune 20% + recover stays slower than ffn prune 30% + recover at 3756.4/s in this run.
block 0 ffn prune 30% + recover scored 0.8691 at 3309.8/s. The floor is 0.8657, so the row clears the floor.
int8 of block 0 ffn prune 30% + recover scored 0.8689 at 3308.4/s with 537376 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 of block 0 ffn prune 30% + recover stays slower than ffn prune 30% + recover at 3756.4/s in this run.
int8 scaled of block 0 ffn prune 30% + recover scored 0.8689 at 3198.0/s with 93696 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 scaled of block 0 ffn prune 30% + recover stays slower than ffn prune 30% + recover at 3756.4/s in this run.
block 1 ffn prune 10% + recover scored 0.8721 at 3019.5/s. The floor is 0.8657, so the row clears the floor.
int8 of block 1 ffn prune 10% + recover scored 0.8715 at 3013.3/s with 564208 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 of block 1 ffn prune 10% + recover stays slower than ffn prune 30% + recover at 3756.4/s in this run.
int8 scaled of block 1 ffn prune 10% + recover scored 0.8715 at 2922.1/s with 97440 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 scaled of block 1 ffn prune 10% + recover stays slower than ffn prune 30% + recover at 3756.4/s in this run.
block 1 ffn prune 20% + recover scored 0.8742 at 3120.8/s. The floor is 0.8657, so the row clears the floor.
int8 of block 1 ffn prune 20% + recover scored 0.8739 at 3120.1/s with 550792 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 of block 1 ffn prune 20% + recover stays slower than ffn prune 30% + recover at 3756.4/s in this run.
int8 scaled of block 1 ffn prune 20% + recover scored 0.8739 at 2978.5/s with 95568 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 scaled of block 1 ffn prune 20% + recover stays slower than ffn prune 30% + recover at 3756.4/s in this run.
block 1 ffn prune 30% + recover scored 0.8722 at 3223.9/s. The floor is 0.8657, so the row clears the floor.
int8 of block 1 ffn prune 30% + recover scored 0.8720 at 3205.5/s with 537376 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 of block 1 ffn prune 30% + recover stays slower than ffn prune 30% + recover at 3756.4/s in this run.
int8 scaled of block 1 ffn prune 30% + recover scored 0.8720 at 3116.3/s with 93696 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 scaled of block 1 ffn prune 30% + recover stays slower than ffn prune 30% + recover at 3756.4/s in this run.
block 1 head prune 1 + recover scored 0.8678 at 2908.8/s. The floor is 0.8657, so the row clears the floor.
int8 of block 1 head prune 1 + recover scored 0.8681 at 2929.6/s with 543440 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 of block 1 head prune 1 + recover stays slower than ffn prune 30% + recover at 3756.4/s in this run.
int8 scaled of block 1 head prune 1 + recover scored 0.8681 at 2791.8/s with 94304 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 scaled of block 1 head prune 1 + recover stays slower than ffn prune 30% + recover at 3756.4/s in this run.
block 0 head prune 1 + recover 800 scored 0.8716 at 2836.8/s. The floor is 0.8657, so the row clears the floor.
int8 of block 0 head prune 1 + recover 800 scored 0.8719 at 2869.9/s with 543440 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 of block 0 head prune 1 + recover 800 stays slower than ffn prune 30% + recover at 3756.4/s in this run.
int8 scaled of block 0 head prune 1 + recover 800 scored 0.8719 at 2787.3/s with 94304 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 scaled of block 0 head prune 1 + recover 800 stays slower than ffn prune 30% + recover at 3756.4/s in this run.
head prune 1 + recover 800 scored 0.8714 at 2911.1/s. The floor is 0.8657, so the row clears the floor.
int8 of head prune 1 + recover 800 scored 0.8708 at 2910.8/s with 510288 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 of head prune 1 + recover 800 stays slower than ffn prune 30% + recover at 3756.4/s in this run.
int8 scaled of head prune 1 + recover 800 scored 0.8708 at 2840.4/s with 89440 stored bytes. The floor is 0.8657, so the row clears the floor.
int8 scaled of head prune 1 + recover 800 stays slower than ffn prune 30% + recover at 3756.4/s in this run.
ffn prune 30% + recover scored 0.8688 at 3756.4/s.

## Limitations

NumPy float64 on CPU, one batch size. Scaled INT8 accumulates in float64; it does not claim an integer GEMM. This run quantizes dense recovered single-site nets and the two 800-step head recoveries. Factored nets stay out of this path. The published transformer report and the earlier INT8 notes are separate measurements.
