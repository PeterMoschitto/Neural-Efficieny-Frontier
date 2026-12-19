# Transformer longer-recovery PyTorch runtime

The 800-step recovery rows were timed in NumPy. This note times the same six rows again with a float64 PyTorch forward, on the same machine and in the same process as a NumPy re-timing.

The specification is `docs/specs/transformer-longer-recovery-runtime.md`. The NumPy longer-recovery note and the 400-step dual-kernel note are unchanged.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. NumPy timed loop: BLAS threads openblas=1, openmp=1. PyTorch timed loop: torch threads=1.

The checkpoint re-scored at test accuracy 0.8744. The floor is 0.99 of that re-score, 0.8657. NumPy and PyTorch must agree on accuracy within 1e-12 for every row. A larger gap fails the run.

Latency times one batch of 64 test images. 20 warmup iterations are discarded and 100 iterations are kept. For each row NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.

## Results

| Config | Acc | FLOPs | Bytes | NumPy p50 ms | NumPy /s | Torch p50 ms | Torch /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 2477824 | 576592 | 22.267 | 2866.6 | 6.444 | 9902.7 |
| ffn prune 30% + recover | 0.8688 | 2147072 | 498160 | 17.105 | 3737.8 | 5.631 | 11352.7 |
| head prune 1 + recover | 0.8626 | 2162304 | 510288 | 21.641 | 2956.6 | 5.687 | 11260.9 |
| head prune 1 + recover 800 | 0.8714 | 2162304 | 510288 | 21.964 | 2913.5 | 5.704 | 11221.6 |
| head prune 1 + ffn prune 30% + recover | 0.8626 | 1831552 | 431856 | 16.517 | 3871.5 | 4.827 | 13244.1 |
| head prune 1 + ffn prune 30% + recover 800 | 0.8678 | 1831552 | 431856 | 16.729 | 3823.1 | 4.968 | 12874.7 |

## Choice under the floor

NumPy: **head prune 1 + ffn prune 30% + recover 800**, accuracy 0.8678, throughput 3823.1 examples per second.

PyTorch: **head prune 1 + ffn prune 30% + recover 800**, accuracy 0.8678, throughput 12874.7 examples per second.

Both runtimes pick **head prune 1 + ffn prune 30% + recover 800**.

## Reading

head prune 1 + ffn prune 30% + recover 800 scored 0.8678. The floor is 0.8657. NumPy throughput was 3823.1; PyTorch throughput was 12874.7.
ffn prune 30% + recover scored 0.8688. NumPy throughput was 3737.8; PyTorch throughput was 11352.7.
head prune 1 + recover 800 scored 0.8714. NumPy throughput was 2913.5; PyTorch throughput was 11221.6.

## Limitations

This is float64 on CPU, one batch size, one thread per timed loop. NumPy reported BLAS threads openblas=1, openmp=1. PyTorch reported torch threads=1. A CUDA build of PyTorch may be installed and still unused. Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. This table covers the six longer-recovery rows only.
