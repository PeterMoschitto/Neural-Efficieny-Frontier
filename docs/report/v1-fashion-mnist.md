# Neural efficiency frontier, version 1

How far can the computation of one trained Fashion-MNIST network change before its useful behavior drops, and which of those changes is faster once it is timed?

The network is a multilayer perceptron, 784 → 128 → 64 → 10, trained from scratch in NumPy. The baseline is the seed-0 checkpoint. Conversions are INT8 weights, structured pruning, and low-rank factorization, plus a 400-step Adam recovery on the training set for the rows that say so. Derivations live in `docs/learning/`. This note is the measurement.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. Timed loop: BLAS threads openblas=1.

Accuracy is the fraction of the 10,000 test images whose largest probability matches the label. Agreement is the fraction whose predicted class matches the baseline. Both use the full test set, once, after the configuration is frozen. The test set did not choose the pruning fractions, the ranks, or the recovery cap.

Latency times one fixed batch of 64 test images. 20 warmup iterations are discarded. The next 100 iterations are kept. The table reports the median and the 95th percentile of those iterations. Throughput is the timed examples divided by the sum of the timed iterations, so warmup is not in the rate. BLAS is limited to one thread for the timed loop when the runtime allows it. The hardware line is the thread count that limit reported.

FLOPs count multiply-adds from the matrix shapes that actually run, two per product entry. Stored bytes are the parameters as kept: int8 codes plus float scales and biases for an INT8 row, float64 weights and biases otherwise. Activation bytes are an accounting estimate of the input, pre-activations, and hidden outputs retained for the timed batch. They are not a resident-set measurement. No power or energy is claimed.

The quality floor is 0.99 of the baseline accuracy, which means test accuracy at least 0.8739. The choice is the highest throughput among rows that clear it. The floor is not lowered when none do.

## Results

| Config | Accuracy | Agreement | FLOPs | Bytes | p50 ms | p95 ms | Throughput /s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.8827 | 1.0000 | 218368 | 875088 | 0.240 | 0.299 | 260309.4 |
| int8 dequant | 0.8825 | 0.9968 | 218368 | 112416 | 0.238 | 0.255 | 265830.9 |
| int8 scaled | 0.8825 | 0.9968 | 218368 | 112416 | 0.279 | 0.326 | 223858.9 |
| prune 10% | 0.8783 | 0.9511 | 196504 | 787488 | 0.223 | 0.260 | 280927.4 |
| prune 10% + recover | 0.8841 | 0.9411 | 196504 | 787488 | 0.225 | 0.275 | 276679.8 |
| prune 20% | 0.8515 | 0.9013 | 173256 | 694344 | 0.214 | 0.248 | 294019.6 |
| prune 20% + recover | 0.8853 | 0.9454 | 173256 | 694344 | 0.216 | 0.248 | 289813.8 |
| prune 30% | 0.8013 | 0.8423 | 150120 | 601640 | 0.182 | 0.226 | 342932.1 |
| prune 30% + recover | 0.8819 | 0.9412 | 150120 | 601640 | 0.183 | 0.220 | 342569.4 |
| low-rank 0.5 | 0.5635 | 0.5779 | 129764 | 521480 | 0.169 | 0.204 | 370840.8 |
| low-rank 0.5 + recover | 0.8469 | 0.8787 | 129764 | 521480 | 0.174 | 0.187 | 362042.6 |
| low-rank 0.25 | 0.4293 | 0.4311 | 64808 | 261248 | 0.107 | 0.135 | 584408.3 |
| low-rank 0.25 + recover | 0.6953 | 0.7140 | 64808 | 261248 | 0.112 | 0.153 | 552532.6 |
| prune 20% + low-rank 0.5 | 0.5712 | 0.5830 | 99154 | 398592 | 0.157 | 0.198 | 396050.6 |
| prune 20% + low-rank 0.5 + recover | 0.8429 | 0.8789 | 99154 | 398592 | 0.163 | 0.197 | 382339.0 |
| int8 of prune 20% + recover | 0.8853 | 0.9459 | 173256 | 89268 | 0.213 | 0.246 | 293393.9 |
| int8 of low-rank 0.5 + recover | 0.8468 | 0.8796 | 129764 | 69730 | 0.172 | 0.201 | 363089.2 |

Pareto frontier, accuracy against throughput: prune 30% + recover, low-rank 0.5 + recover, low-rank 0.25, low-rank 0.25 + recover, prune 20% + low-rank 0.5 + recover, int8 of prune 20% + recover, int8 of low-rank 0.5 + recover.

The scaled INT8 path stores 112416 bytes against the baseline's 875088 and keeps the same 218368 FLOPs. Its throughput was 223859 examples per second against the baseline's 260309. On this runtime the smaller stored form was slower.

The dequant path multiplies the same shapes as the baseline. Its throughput was 265831 examples per second against 260309, within 5% on this run.

Chosen configuration: **prune 30% + recover**. Test accuracy 0.8819, agreement 0.9412, median latency 0.183 ms, throughput 342569.4 examples per second.

## Limitations

This is a small MLP timed in NumPy on one CPU, at one batch size. The timed loop reported BLAS threads openblas=1. A smaller FLOP count is a property of the shapes. The throughput column is one run of the timed loop, so configurations a few percent apart can swap order on a repeat. Weight-only INT8 does not quantize activations. Recovery is 400 Adam steps, not a search over training budgets. Low-rank factors are an SVD truncation of the trained weights. Nothing here is a new architecture, an energy measurement, or a comparison with an unpublished converter.
