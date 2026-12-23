# Transformer INT8 of recovered head and FFN combinations PyTorch runtime

The INT8 recovered-combination rows were timed in NumPy. This note times the same 17 rows again with a float64 PyTorch forward, on the same machine and in the same process as a NumPy re-timing.

The specification is `docs/specs/transformer-int8-recovered-combinations-runtime.md`. The NumPy INT8 recovered-combination note and the earlier dual-kernel notes are unchanged.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. NumPy timed loop: BLAS threads openmp=1, openblas=1. PyTorch timed loop: torch threads=1.

The checkpoint re-scored at test accuracy 0.8744. The floor is 0.99 of that re-score, 0.8657. NumPy and PyTorch must agree on accuracy within 1e-12 for every row. A larger gap fails the run.

Each combination is recovered for its published budget before quantization: 400 Adam steps, or 800 where that longer budget is the published recovered row. Latency times one batch of 64 test images. 20 warmup iterations are discarded and 100 iterations are kept. For each row NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.

## Results

| Config | Acc | FLOPs | Bytes | NumPy p50 ms | NumPy /s | Torch p50 ms | Torch /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 2477824 | 576592 | 22.102 | 2892.5 | 6.524 | 9790.2 |
| ffn prune 30% + recover | 0.8688 | 2147072 | 498160 | 16.992 | 3761.1 | 5.628 | 11360.4 |
| head prune 1 + ffn prune 30% + recover 800 | 0.8678 | 1831552 | 431856 | 16.632 | 3844.2 | 5.062 | 12649.3 |
| int8 of head prune 1 + ffn prune 30% + recover 800 | 0.8685 | 1831552 | 431856 | 16.573 | 3855.6 | 4.958 | 12867.9 |
| int8 scaled of head prune 1 + ffn prune 30% + recover 800 | 0.8685 | 1831552 | 78496 | 17.244 | 3707.1 | 5.447 | 11747.5 |
| block 0 head prune 1 + block 1 ffn prune 30% + recover | 0.8663 | 2154688 | 504224 | 19.497 | 3267.4 | 5.778 | 11053.6 |
| int8 of block 0 head prune 1 + block 1 ffn prune 30% + recover | 0.8668 | 2154688 | 504224 | 19.666 | 3252.5 | 5.989 | 10681.3 |
| int8 scaled of block 0 head prune 1 + block 1 ffn prune 30% + recover | 0.8668 | 2154688 | 88832 | 20.254 | 3156.1 | 6.403 | 9989.8 |
| block 1 head prune 1 + block 1 ffn prune 30% + recover | 0.8692 | 2154688 | 504224 | 19.666 | 3251.9 | 5.935 | 10785.6 |
| int8 of block 1 head prune 1 + block 1 ffn prune 30% + recover | 0.8690 | 2154688 | 504224 | 19.507 | 3279.1 | 5.788 | 11048.1 |
| int8 scaled of block 1 head prune 1 + block 1 ffn prune 30% + recover | 0.8690 | 2154688 | 88832 | 20.056 | 3186.5 | 6.184 | 10344.7 |
| block 0 head prune 1 + block 0 ffn prune 30% + recover 800 | 0.8731 | 2154688 | 504224 | 19.539 | 3269.7 | 5.733 | 11159.3 |
| int8 of block 0 head prune 1 + block 0 ffn prune 30% + recover 800 | 0.8725 | 2154688 | 504224 | 19.539 | 3268.2 | 5.741 | 11136.5 |
| int8 scaled of block 0 head prune 1 + block 0 ffn prune 30% + recover 800 | 0.8725 | 2154688 | 88832 | 20.180 | 3167.9 | 6.217 | 10283.0 |
| block 1 head prune 1 + block 0 ffn prune 30% + recover 800 | 0.8738 | 2154688 | 504224 | 19.204 | 3328.8 | 5.793 | 11033.2 |
| int8 of block 1 head prune 1 + block 0 ffn prune 30% + recover 800 | 0.8742 | 2154688 | 504224 | 19.284 | 3313.9 | 5.899 | 10842.9 |
| int8 scaled of block 1 head prune 1 + block 0 ffn prune 30% + recover 800 | 0.8742 | 2154688 | 88832 | 19.912 | 3209.2 | 6.469 | 9880.9 |

## Choice under the floor

NumPy: **int8 of head prune 1 + ffn prune 30% + recover 800**, accuracy 0.8685, throughput 3855.6 examples per second.

PyTorch: **int8 of head prune 1 + ffn prune 30% + recover 800**, accuracy 0.8685, throughput 12867.9 examples per second.

Both runtimes pick **int8 of head prune 1 + ffn prune 30% + recover 800**.

## Reading

head prune 1 + ffn prune 30% + recover 800 scored 0.8678. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3844.2; PyTorch throughput was 12649.3.
int8 of head prune 1 + ffn prune 30% + recover 800 scored 0.8685. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3855.6; PyTorch throughput was 12867.9.
int8 of head prune 1 + ffn prune 30% + recover 800 is faster than ffn prune 30% + recover on both kernels.
int8 scaled of head prune 1 + ffn prune 30% + recover 800 scored 0.8685. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3707.1; PyTorch throughput was 11747.5.
The two kernels disagree on whether int8 scaled of head prune 1 + ffn prune 30% + recover 800 is faster than ffn prune 30% + recover.
block 0 head prune 1 + block 1 ffn prune 30% + recover scored 0.8663. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3267.4; PyTorch throughput was 11053.6.
int8 of block 0 head prune 1 + block 1 ffn prune 30% + recover scored 0.8668. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3252.5; PyTorch throughput was 10681.3.
int8 of block 0 head prune 1 + block 1 ffn prune 30% + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
int8 scaled of block 0 head prune 1 + block 1 ffn prune 30% + recover scored 0.8668. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3156.1; PyTorch throughput was 9989.8.
int8 scaled of block 0 head prune 1 + block 1 ffn prune 30% + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
block 1 head prune 1 + block 1 ffn prune 30% + recover scored 0.8692. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3251.9; PyTorch throughput was 10785.6.
int8 of block 1 head prune 1 + block 1 ffn prune 30% + recover scored 0.8690. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3279.1; PyTorch throughput was 11048.1.
int8 of block 1 head prune 1 + block 1 ffn prune 30% + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
int8 scaled of block 1 head prune 1 + block 1 ffn prune 30% + recover scored 0.8690. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3186.5; PyTorch throughput was 10344.7.
int8 scaled of block 1 head prune 1 + block 1 ffn prune 30% + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
block 0 head prune 1 + block 0 ffn prune 30% + recover 800 scored 0.8731. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3269.7; PyTorch throughput was 11159.3.
int8 of block 0 head prune 1 + block 0 ffn prune 30% + recover 800 scored 0.8725. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3268.2; PyTorch throughput was 11136.5.
int8 of block 0 head prune 1 + block 0 ffn prune 30% + recover 800 clears the floor and stays slower than ffn prune 30% + recover on both kernels.
int8 scaled of block 0 head prune 1 + block 0 ffn prune 30% + recover 800 scored 0.8725. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3167.9; PyTorch throughput was 10283.0.
int8 scaled of block 0 head prune 1 + block 0 ffn prune 30% + recover 800 clears the floor and stays slower than ffn prune 30% + recover on both kernels.
block 1 head prune 1 + block 0 ffn prune 30% + recover 800 scored 0.8738. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3328.8; PyTorch throughput was 11033.2.
int8 of block 1 head prune 1 + block 0 ffn prune 30% + recover 800 scored 0.8742. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3313.9; PyTorch throughput was 10842.9.
int8 of block 1 head prune 1 + block 0 ffn prune 30% + recover 800 clears the floor and stays slower than ffn prune 30% + recover on both kernels.
int8 scaled of block 1 head prune 1 + block 0 ffn prune 30% + recover 800 scored 0.8742. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3209.2; PyTorch throughput was 9880.9.
int8 scaled of block 1 head prune 1 + block 0 ffn prune 30% + recover 800 clears the floor and stays slower than ffn prune 30% + recover on both kernels.
ffn prune 30% + recover scored 0.8688. NumPy throughput was 3761.1; PyTorch throughput was 11360.4.

## Limitations

This is float64 on CPU, one batch size, one thread per timed loop. NumPy reported BLAS threads openmp=1, openblas=1. PyTorch reported torch threads=1. A CUDA build of PyTorch may be installed and still unused. Scaled INT8 still multiplies float activations; it does not claim an integer GEMM. Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. This table covers the 17 INT8 recovered-combination rows only.
