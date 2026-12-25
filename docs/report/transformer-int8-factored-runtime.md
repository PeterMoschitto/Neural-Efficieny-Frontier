# Transformer INT8 of factored rows PyTorch runtime

The INT8 factored rows were timed in NumPy. This note times the same 14 rows again with a float64 PyTorch forward, on the same machine and in the same process as a NumPy re-timing.

The specification is `docs/specs/transformer-int8-factored-runtime.md`. The NumPy INT8 factored note and the earlier dual-kernel notes are unchanged.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. NumPy timed loop: BLAS threads openblas=1, openmp=1. PyTorch timed loop: torch threads=1.

The checkpoint re-scored at test accuracy 0.8744. The floor is 0.99 of that re-score, 0.8657. NumPy and PyTorch must agree on accuracy within 1e-12 for every row. A larger gap fails the run.

Each factored net is rebuilt with the recovery budget that first published its recovered accuracy. The 800-step post-factor rows recover 400 steps after the prune, then 800 steps after factoring. Latency times one batch of 64 test images. 20 warmup iterations are discarded and 100 iterations are kept. For each row NumPy is timed first, then PyTorch. Throughput divides the timed examples by the sum of the timed durations. CUDA is not used.

## Results

| Config | Acc | FLOPs | Bytes | NumPy p50 ms | NumPy /s | Torch p50 ms | Torch /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8744 | 2477824 | 576592 | 22.421 | 2853.1 | 6.718 | 9518.8 |
| ffn prune 30% + recover | 0.8688 | 2147072 | 498160 | 17.073 | 3747.1 | 5.801 | 11025.9 |
| ffn low-rank 0.5 + recover | 0.8667 | 2199296 | 512080 | 22.221 | 2878.6 | 6.557 | 9757.7 |
| int8 of ffn low-rank 0.5 + recover | 0.8660 | 2199296 | 512080 | 22.201 | 2880.4 | 6.562 | 9743.0 |
| int8 scaled of ffn low-rank 0.5 + recover | 0.8660 | 2199296 | 93024 | 22.985 | 2782.9 | 7.346 | 8713.3 |
| ffn prune 20% + low-rank 0.5 + recover | 0.8658 | 2090496 | 486080 | 18.948 | 3376.6 | 6.025 | 10617.9 |
| int8 of ffn prune 20% + low-rank 0.5 + recover | 0.8657 | 2090496 | 486080 | 18.968 | 3358.3 | 6.038 | 10587.4 |
| int8 scaled of ffn prune 20% + low-rank 0.5 + recover | 0.8657 | 2090496 | 89024 | 19.572 | 3266.4 | 6.667 | 9588.6 |
| ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 | 0.8743 | 2033920 | 472560 | 17.388 | 3677.9 | 5.743 | 11139.1 |
| int8 of ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 | 0.8742 | 2033920 | 472560 | 17.365 | 3681.6 | 5.712 | 11189.1 |
| int8 scaled of ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 | 0.8742 | 2033920 | 86944 | 17.907 | 3570.9 | 6.306 | 10142.2 |
| ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 0.8683 | 1698816 | 393200 | 16.922 | 3779.6 | 5.487 | 11663.6 |
| int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 0.8678 | 1698816 | 393200 | 16.924 | 3779.4 | 5.487 | 11664.2 |
| int8 scaled of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 | 0.8678 | 1698816 | 76064 | 17.470 | 3654.5 | 6.062 | 10512.7 |

## Choice under the floor

NumPy: **ffn low-rank 0.25 of ffn prune 30% + recover + recover 800**, accuracy 0.8683, throughput 3779.6 examples per second.

PyTorch: **int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800**, accuracy 0.8678, throughput 11664.2 examples per second.

The choices differ. NumPy picks **ffn low-rank 0.25 of ffn prune 30% + recover + recover 800** and PyTorch picks **int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800**.

## Reading

ffn low-rank 0.5 + recover scored 0.8667. The floor is 0.8657, so the row clears the floor. NumPy throughput was 2878.6; PyTorch throughput was 9757.7.
int8 of ffn low-rank 0.5 + recover scored 0.8660. The floor is 0.8657, so the row clears the floor. NumPy throughput was 2880.4; PyTorch throughput was 9743.0.
int8 of ffn low-rank 0.5 + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
int8 scaled of ffn low-rank 0.5 + recover scored 0.8660. The floor is 0.8657, so the row clears the floor. NumPy throughput was 2782.9; PyTorch throughput was 8713.3.
int8 scaled of ffn low-rank 0.5 + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
ffn prune 20% + low-rank 0.5 + recover scored 0.8658. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3376.6; PyTorch throughput was 10617.9.
int8 of ffn prune 20% + low-rank 0.5 + recover scored 0.8657. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3358.3; PyTorch throughput was 10587.4.
int8 of ffn prune 20% + low-rank 0.5 + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
int8 scaled of ffn prune 20% + low-rank 0.5 + recover scored 0.8657. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3266.4; PyTorch throughput was 9588.6.
int8 scaled of ffn prune 20% + low-rank 0.5 + recover clears the floor and stays slower than ffn prune 30% + recover on both kernels.
ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 scored 0.8743. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3677.9; PyTorch throughput was 11139.1.
int8 of ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 scored 0.8742. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3681.6; PyTorch throughput was 11189.1.
The two kernels disagree on whether int8 of ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 is faster than ffn prune 30% + recover.
int8 scaled of ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 scored 0.8742. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3570.9; PyTorch throughput was 10142.2.
int8 scaled of ffn low-rank 0.5 of ffn prune 30% + recover + recover 800 clears the floor and stays slower than ffn prune 30% + recover on both kernels.
ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 scored 0.8683. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3779.6; PyTorch throughput was 11663.6.
int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 scored 0.8678. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3779.4; PyTorch throughput was 11664.2.
int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 is faster than ffn prune 30% + recover on both kernels.
int8 scaled of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 scored 0.8678. The floor is 0.8657, so the row clears the floor. NumPy throughput was 3654.5; PyTorch throughput was 10512.7.
int8 scaled of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800 clears the floor and stays slower than ffn prune 30% + recover on both kernels.
ffn prune 30% + recover scored 0.8688. NumPy throughput was 3747.1; PyTorch throughput was 11025.9.

## Limitations

This is float64 on CPU, one batch size, one thread per timed loop. NumPy reported BLAS threads openblas=1, openmp=1. PyTorch reported torch threads=1. A CUDA build of PyTorch may be installed and still unused. Scaled INT8 still multiplies float activations; it does not claim an integer GEMM. Throughput is one run of 100 iterations, so rows a few percent apart can swap on a repeat. This table covers the 14 INT8 factored rows only.
