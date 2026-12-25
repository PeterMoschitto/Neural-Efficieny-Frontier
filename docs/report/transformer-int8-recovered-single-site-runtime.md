# Transformer INT8 of recovered single-site rows PyTorch runtime

The INT8 recovered single-site rows were timed in NumPy. This note times the same 29 rows again with a float64 PyTorch forward, on the same machine and in the same process as a NumPy re-timing.

The specification is `docs/specs/transformer-int8-recovered-single-site-runtime.md`. The NumPy INT8 recovered single-site note and the earlier dual-kernel notes are unchanged.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. NumPy timed loop: BLAS threads openmp=1, openblas=1. PyTorch timed loop: torch threads=1.

The checkpoint re-scored at test accuracy 0.8744. The floor is 0.99 of that re-score, 0.8657. NumPy and PyTorch must agree on accuracy within 1e-12 for every row. A larger gap fails the run.

Each recovered net is recovered for its published budget before quantization: 400 Adam steps, or 800 where that longer budget is the published recovered row. Latency times one batch of 64 test images. 20 warmup iterations are discarded and 100 iterations are kept. For each row NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.

## Results

| Config | Acc | FLOPs | Bytes | NumPy p50 ms | NumPy /s | Torch p50 ms | Torch /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 2477824 | 576592 | 22.295 | 2867.4 | 6.589 | 9700.6 |
| ffn prune 30% + recover | 0.8688 | 2147072 | 498160 | 17.018 | 3754.2 | 5.683 | 11262.3 |
| block 0 ffn prune 10% + recover | 0.8728 | 2425600 | 564208 | 21.417 | 2984.0 | 6.585 | 9722.3 |
| int8 of block 0 ffn prune 10% + recover | 0.8728 | 2425600 | 564208 | 21.441 | 2980.8 | 6.417 | 9956.6 |
| int8 scaled of block 0 ffn prune 10% + recover | 0.8728 | 2425600 | 97440 | 21.782 | 2937.5 | 6.943 | 9226.1 |
| block 0 ffn prune 20% + recover | 0.8727 | 2369024 | 550792 | 20.464 | 3127.9 | 6.305 | 10136.0 |
| int8 of block 0 ffn prune 20% + recover | 0.8727 | 2369024 | 550792 | 20.418 | 3128.8 | 6.381 | 10012.9 |
| int8 scaled of block 0 ffn prune 20% + recover | 0.8727 | 2369024 | 95568 | 21.009 | 3042.8 | 6.788 | 9427.2 |
| block 0 ffn prune 30% + recover | 0.8691 | 2312448 | 537376 | 19.405 | 3295.9 | 6.155 | 10395.5 |
| int8 of block 0 ffn prune 30% + recover | 0.8689 | 2312448 | 537376 | 19.565 | 3270.6 | 6.346 | 10080.5 |
| int8 scaled of block 0 ffn prune 30% + recover | 0.8689 | 2312448 | 93696 | 20.118 | 3174.9 | 6.899 | 9277.8 |
| block 1 ffn prune 10% + recover | 0.8721 | 2425600 | 564208 | 21.454 | 2981.3 | 6.686 | 9580.9 |
| int8 of block 1 ffn prune 10% + recover | 0.8715 | 2425600 | 564208 | 21.493 | 2975.4 | 6.710 | 9541.3 |
| int8 scaled of block 1 ffn prune 10% + recover | 0.8715 | 2425600 | 97440 | 21.883 | 2922.3 | 7.195 | 8904.7 |
| block 1 ffn prune 20% + recover | 0.8742 | 2369024 | 550792 | 20.652 | 3096.3 | 6.372 | 10030.2 |
| int8 of block 1 ffn prune 20% + recover | 0.8739 | 2369024 | 550792 | 20.633 | 3098.1 | 6.361 | 10053.3 |
| int8 scaled of block 1 ffn prune 20% + recover | 0.8739 | 2369024 | 95568 | 21.026 | 3040.9 | 6.856 | 9332.6 |
| block 1 ffn prune 30% + recover | 0.8722 | 2312448 | 537376 | 19.811 | 3218.5 | 6.165 | 10357.8 |
| int8 of block 1 ffn prune 30% + recover | 0.8720 | 2312448 | 537376 | 19.778 | 3235.4 | 6.160 | 10377.2 |
| int8 scaled of block 1 ffn prune 30% + recover | 0.8720 | 2312448 | 93696 | 20.180 | 3169.8 | 6.692 | 9562.4 |
| block 1 head prune 1 + recover | 0.8678 | 2320064 | 543440 | 22.246 | 2878.6 | 6.246 | 10240.5 |
| int8 of block 1 head prune 1 + recover | 0.8681 | 2320064 | 543440 | 22.041 | 2901.5 | 6.436 | 9940.7 |
| int8 scaled of block 1 head prune 1 + recover | 0.8681 | 2320064 | 94304 | 22.500 | 2842.8 | 6.989 | 9157.1 |
| block 0 head prune 1 + recover 800 | 0.8716 | 2320064 | 543440 | 22.271 | 2872.3 | 6.265 | 10197.1 |
| int8 of block 0 head prune 1 + recover 800 | 0.8719 | 2320064 | 543440 | 22.431 | 2850.1 | 6.468 | 9895.2 |
| int8 scaled of block 0 head prune 1 + recover 800 | 0.8719 | 2320064 | 94304 | 22.984 | 2782.2 | 6.996 | 9148.6 |
| head prune 1 + recover 800 | 0.8714 | 2162304 | 510288 | 21.909 | 2918.5 | 5.865 | 10909.2 |
| int8 of head prune 1 + recover 800 | 0.8708 | 2162304 | 510288 | 22.079 | 2896.9 | 6.063 | 10557.8 |
| int8 scaled of head prune 1 + recover 800 | 0.8708 | 2162304 | 89440 | 22.476 | 2843.4 | 6.319 | 10125.3 |

## Choice under the floor

NumPy: **ffn prune 30% + recover**, accuracy 0.8688, throughput 3754.2 examples per second.

PyTorch: **ffn prune 30% + recover**, accuracy 0.8688, throughput 11262.3 examples per second.

Both runtimes pick **ffn prune 30% + recover**.

## Reading

block 0 ffn prune 10% + recover scored 0.8728. The floor is 0.8657, so the row clears the floor. NumPy throughput was 2984.0; PyTorch throughput was 9722.3.
int8 of block 0 ffn prune 10% + recover scored 0.8728. The floor is 0.8657, so the row clears the floor. NumPy throughput was 2980.8; PyTorch throughput was 9956.6.
int8 of block 0 ffn prune 10% + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
int8 scaled of block 0 ffn prune 10% + recover scored 0.8728. The floor is 0.8657, so the row clears the floor. NumPy throughput was 2937.5; PyTorch throughput was 9226.1.
int8 scaled of block 0 ffn prune 10% + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
block 0 ffn prune 20% + recover scored 0.8727. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3127.9; PyTorch throughput was 10136.0.
int8 of block 0 ffn prune 20% + recover scored 0.8727. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3128.8; PyTorch throughput was 10012.9.
int8 of block 0 ffn prune 20% + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
int8 scaled of block 0 ffn prune 20% + recover scored 0.8727. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3042.8; PyTorch throughput was 9427.2.
int8 scaled of block 0 ffn prune 20% + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
block 0 ffn prune 30% + recover scored 0.8691. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3295.9; PyTorch throughput was 10395.5.
int8 of block 0 ffn prune 30% + recover scored 0.8689. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3270.6; PyTorch throughput was 10080.5.
int8 of block 0 ffn prune 30% + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
int8 scaled of block 0 ffn prune 30% + recover scored 0.8689. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3174.9; PyTorch throughput was 9277.8.
int8 scaled of block 0 ffn prune 30% + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
block 1 ffn prune 10% + recover scored 0.8721. The floor is 0.8657, so the row clears the floor. NumPy throughput was 2981.3; PyTorch throughput was 9580.9.
int8 of block 1 ffn prune 10% + recover scored 0.8715. The floor is 0.8657, so the row clears the floor. NumPy throughput was 2975.4; PyTorch throughput was 9541.3.
int8 of block 1 ffn prune 10% + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
int8 scaled of block 1 ffn prune 10% + recover scored 0.8715. The floor is 0.8657, so the row clears the floor. NumPy throughput was 2922.3; PyTorch throughput was 8904.7.
int8 scaled of block 1 ffn prune 10% + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
block 1 ffn prune 20% + recover scored 0.8742. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3096.3; PyTorch throughput was 10030.2.
int8 of block 1 ffn prune 20% + recover scored 0.8739. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3098.1; PyTorch throughput was 10053.3.
int8 of block 1 ffn prune 20% + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
int8 scaled of block 1 ffn prune 20% + recover scored 0.8739. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3040.9; PyTorch throughput was 9332.6.
int8 scaled of block 1 ffn prune 20% + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
block 1 ffn prune 30% + recover scored 0.8722. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3218.5; PyTorch throughput was 10357.8.
int8 of block 1 ffn prune 30% + recover scored 0.8720. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3235.4; PyTorch throughput was 10377.2.
int8 of block 1 ffn prune 30% + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
int8 scaled of block 1 ffn prune 30% + recover scored 0.8720. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3169.8; PyTorch throughput was 9562.4.
int8 scaled of block 1 ffn prune 30% + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
block 1 head prune 1 + recover scored 0.8678. The floor is 0.8657, so the row clears the floor. NumPy throughput was 2878.6; PyTorch throughput was 10240.5.
int8 of block 1 head prune 1 + recover scored 0.8681. The floor is 0.8657, so the row clears the floor. NumPy throughput was 2901.5; PyTorch throughput was 9940.7.
int8 of block 1 head prune 1 + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
int8 scaled of block 1 head prune 1 + recover scored 0.8681. The floor is 0.8657, so the row clears the floor. NumPy throughput was 2842.8; PyTorch throughput was 9157.1.
int8 scaled of block 1 head prune 1 + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
block 0 head prune 1 + recover 800 scored 0.8716. The floor is 0.8657, so the row clears the floor. NumPy throughput was 2872.3; PyTorch throughput was 10197.1.
int8 of block 0 head prune 1 + recover 800 scored 0.8719. The floor is 0.8657, so the row clears the floor. NumPy throughput was 2850.1; PyTorch throughput was 9895.2.
int8 of block 0 head prune 1 + recover 800 clears the floor and stays slower than ffn prune 30% + recover on both kernels.
int8 scaled of block 0 head prune 1 + recover 800 scored 0.8719. The floor is 0.8657, so the row clears the floor. NumPy throughput was 2782.2; PyTorch throughput was 9148.6.
int8 scaled of block 0 head prune 1 + recover 800 clears the floor and stays slower than ffn prune 30% + recover on both kernels.
head prune 1 + recover 800 scored 0.8714. The floor is 0.8657, so the row clears the floor. NumPy throughput was 2918.5; PyTorch throughput was 10909.2.
int8 of head prune 1 + recover 800 scored 0.8708. The floor is 0.8657, so the row clears the floor. NumPy throughput was 2896.9; PyTorch throughput was 10557.8.
int8 of head prune 1 + recover 800 clears the floor and stays slower than ffn prune 30% + recover on both kernels.
int8 scaled of head prune 1 + recover 800 scored 0.8708. The floor is 0.8657, so the row clears the floor. NumPy throughput was 2843.4; PyTorch throughput was 10125.3.
int8 scaled of head prune 1 + recover 800 clears the floor and stays slower than ffn prune 30% + recover on both kernels.
ffn prune 30% + recover scored 0.8688. NumPy throughput was 3754.2; PyTorch throughput was 11262.3.

## Limitations

This is float64 on CPU, one batch size, one thread per timed loop. NumPy reported BLAS threads openmp=1, openblas=1. PyTorch reported torch threads=1. A CUDA build of PyTorch may be installed and still unused. Scaled INT8 still multiplies float activations; it does not claim an integer GEMM. Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. This table covers the 29 INT8 recovered single-site rows only.
