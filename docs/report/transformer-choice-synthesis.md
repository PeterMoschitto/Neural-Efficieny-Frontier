# Transformer choice synthesis

Later dual-kernel notes measured rows faster than the published transformer choice and kept that table unchanged. This note times the published choice and those rows under NumPy and PyTorch in one process.

The specification is `docs/specs/transformer-choice-synthesis.md`. The published transformer report and the earlier notes are unchanged.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. NumPy timed loop: BLAS threads openblas=1, openmp=1. PyTorch timed loop: torch threads=1.

The checkpoint re-scored at test accuracy 0.8744. The floor is 0.99 of that re-score, 0.8657. NumPy and PyTorch must agree on accuracy within 1e-12 for every row. A larger gap fails the run.

Recovery is Adam, learning rate 0.001, batch 128, seed 0. The published choice recovers for 400 steps. The combined row recovers for 800 steps. The factored row recovers 400 steps after the prune, then 800 steps after factoring. No recovery runs after quantization. Latency times one batch of 64 test images. 20 warmup iterations are discarded and 100 iterations are kept. For each row NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.

## Results

| Config | Acc | FLOPs | Bytes | NumPy p50 ms | NumPy /s | Torch p50 ms | Torch /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 2477824 | 576592 | 22.222 | 2865.5 | 6.579 | 9715.8 |
| ffn prune 30% + recover | 0.8688 | 2147072 | 498160 | 17.074 | 3745.3 | 5.756 | 11118.8 |
| int8 of ffn prune 30% + recover | 0.8691 | 2147072 | 498160 | 17.158 | 3344.1 | 5.681 | 11236.4 |
| head prune 1 + ffn prune 30% + recover 800 | 0.8678 | 1831552 | 431856 | 16.675 | 3834.8 | 4.984 | 12722.2 |
| int8 of head prune 1 + ffn prune 30% + recover 800 | 0.8685 | 1831552 | 431856 | 16.639 | 3844.0 | 4.919 | 12970.5 |
| ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 0.8683 | 1698816 | 393200 | 16.951 | 3766.2 | 5.512 | 11609.4 |
| int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 0.8678 | 1698816 | 393200 | 17.005 | 3760.6 | 5.532 | 11532.6 |

## Choice under the floor

NumPy: **int8 of head prune 1 + ffn prune 30% + recover 800**, accuracy 0.8685, throughput 3844.0 examples per second.

PyTorch: **int8 of head prune 1 + ffn prune 30% + recover 800**, accuracy 0.8685, throughput 12970.5 examples per second.

Both runtimes pick **int8 of head prune 1 + ffn prune 30% + recover 800**. That row is the transformer choice this note reports.

The published transformer table keeps its 400-step choice.

## Reading

int8 of ffn prune 30% + recover scored 0.8691. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3344.1; PyTorch throughput was 11236.4.
The two kernels disagree on whether int8 of ffn prune 30% + recover is faster than ffn prune 30% + recover.
head prune 1 + ffn prune 30% + recover 800 scored 0.8678. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3834.8; PyTorch throughput was 12722.2.
head prune 1 + ffn prune 30% + recover 800 is faster than ffn prune 30% + recover on both kernels.
int8 of head prune 1 + ffn prune 30% + recover 800 scored 0.8685. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3844.0; PyTorch throughput was 12970.5.
int8 of head prune 1 + ffn prune 30% + recover 800 is faster than ffn prune 30% + recover on both kernels.
ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 scored 0.8683. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3766.2; PyTorch throughput was 11609.4.
ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 is faster than ffn prune 30% + recover on both kernels.
int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 scored 0.8678. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3760.6; PyTorch throughput was 11532.6.
int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 is faster than ffn prune 30% + recover on both kernels.
ffn prune 30% + recover scored 0.8688. NumPy throughput was 3745.3; PyTorch throughput was 11118.8.

## Limitations

This is float64 on CPU, one batch size, one thread per timed loop. NumPy reported BLAS threads openblas=1, openmp=1. PyTorch reported torch threads=1. A CUDA build of PyTorch may be installed and still unused. Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. This table covers the seven synthesis rows only.
