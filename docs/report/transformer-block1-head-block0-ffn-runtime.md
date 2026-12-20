# Transformer block-1 head plus block-0 FFN prune PyTorch runtime

The mixed-site rows were timed in NumPy. This note times the same six rows again with a float64 PyTorch forward, on the same machine and in the same process as a NumPy re-timing.

The specification is `docs/specs/transformer-block1-head-block0-ffn-runtime.md`. The NumPy mixed-site note and the earlier dual-kernel notes are unchanged.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. NumPy timed loop: BLAS threads openmp=1, openblas=1. PyTorch timed loop: torch threads=1.

The checkpoint re-scored at test accuracy 0.8744. The floor is 0.99 of that re-score, 0.8657. NumPy and PyTorch must agree on accuracy within 1e-12 for every row. A larger gap fails the run.

Recovery is 400 Adam steps. Latency times one batch of 64 test images. 20 warmup iterations are discarded and 100 iterations are kept. For each row NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.

## Results

| Config | Acc | FLOPs | Bytes | NumPy p50 ms | NumPy /s | Torch p50 ms | Torch /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 2477824 | 576592 | 22.308 | 2867.7 | 6.558 | 9734.5 |
| ffn prune 30% + recover | 0.8688 | 2147072 | 498160 | 17.322 | 3693.0 | 5.855 | 10929.2 |
| block 0 ffn prune 30% | 0.8529 | 2312448 | 537376 | 19.544 | 3273.3 | 6.059 | 10557.5 |
| block 1 head prune 1 + recover | 0.8678 | 2320064 | 543440 | 22.083 | 2896.1 | 6.332 | 10098.2 |
| block 1 head prune 1 + block 0 ffn prune 30% | 0.8326 | 2154688 | 504224 | 19.789 | 3204.4 | 5.815 | 10605.4 |
| block 1 head prune 1 + block 0 ffn prune 30% + recover | 0.8642 | 2154688 | 504224 | 19.327 | 3310.3 | 5.801 | 11026.9 |

## Choice under the floor

NumPy: **ffn prune 30% + recover**, accuracy 0.8688, throughput 3693.0 examples per second.

PyTorch: **ffn prune 30% + recover**, accuracy 0.8688, throughput 10929.2 examples per second.

Both runtimes pick **ffn prune 30% + recover**.

## Reading

block 1 head prune 1 + block 0 ffn prune 30% scored 0.8326. NumPy throughput was 3204.4; PyTorch throughput was 10605.4.
block 1 head prune 1 + block 0 ffn prune 30% + recover scored 0.8642. The floor is 0.8657, so the row still misses the floor. NumPy throughput was 3310.3; PyTorch throughput was 11026.9.
ffn prune 30% + recover scored 0.8688. NumPy throughput was 3693.0; PyTorch throughput was 10929.2.

## Limitations

This is float64 on CPU, one batch size, one thread per timed loop. NumPy reported BLAS threads openmp=1, openblas=1. PyTorch reported torch threads=1. A CUDA build of PyTorch may be installed and still unused. Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. This table covers the six mixed-site rows only.
