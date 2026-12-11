# Layer sensitivity

Which single layer of the frozen Fashion-MNIST network can be shrunk and still clear the version-1 quality floor?

The specification is `docs/specs/layer-sensitivity.md`. Each row changes one layer. The other matrices stay as they were in the seed-0 checkpoint. Version 1, which shrank both hidden layers together, is unchanged.

## Protocol

Hardware: Python 3.12.3, NumPy 2.5.5, x86_64, 4 logical CPUs. Timed loop: BLAS threads openblas=1.

The checkpoint re-scored at test accuracy 0.8827. The published baseline is 0.8827, and this run is within 0.0001 of it. The floor is 0.99 of that re-score, so a row must reach test accuracy 0.8739. Agreement is the fraction of test images whose predicted class matches the frozen baseline. It is reported and it is not the gate.

Recovery is 400 Adam steps at learning rate 0.001, batch 128, seed 0, on the 55,000 training images. Latency times one batch of 64 test images. 20 warmup iterations are discarded and 100 iterations are kept. Throughput divides those timed examples by the sum of the timed durations. The runs are serial. The hardware line is the BLAS thread count recorded inside the timed loop.

Multiply-adds are `2 * out * in` on the matrices that actually run. Hidden 128 is 200704 of the baseline 218368. Hidden 64 is 16384. The classifier is 1280. The classifier is factored and not pruned, because its ten rows are the ten classes.

A pair is **high** when the unrecovered row clears the floor, **medium** when only the recovered row does, and **low** when the recovered row still misses. The code assigns the word. A layer does not get one word that hides the fraction.

## Results

| Config | Accuracy | Agreement | FLOPs | p50 ms | Throughput /s | Label |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| prune hidden 128 10% | 0.8782 | 0.9734 | 198016 | 0.225 | 281236.9 | high |
| prune hidden 128 10% + recover | 0.8870 | 0.9481 | 198016 | 0.224 | 279164.7 | high |
| prune hidden 128 20% | 0.8657 | 0.9336 | 175968 | 0.216 | 292622.4 | medium |
| prune hidden 128 20% + recover | 0.8809 | 0.9462 | 175968 | 0.218 | 291200.3 | medium |
| prune hidden 128 30% | 0.7938 | 0.8410 | 153920 | 0.185 | 341913.1 | medium |
| prune hidden 128 30% + recover | 0.8845 | 0.9423 | 153920 | 0.184 | 345844.0 | medium |
| prune hidden 64 10% | 0.8830 | 0.9700 | 216712 | 0.238 | 266748.0 | high |
| prune hidden 64 10% + recover | 0.8826 | 0.9421 | 216712 | 0.241 | 262239.3 | high |
| prune hidden 64 20% | 0.8638 | 0.9245 | 215056 | 0.236 | 259401.2 | medium |
| prune hidden 64 20% + recover | 0.8821 | 0.9400 | 215056 | 0.238 | 266845.5 | medium |
| prune hidden 64 30% | 0.8543 | 0.9078 | 213124 | 0.235 | 270209.5 | medium |
| prune hidden 64 30% + recover | 0.8814 | 0.9420 | 213124 | 0.236 | 265845.0 | medium |
| low-rank hidden 128 0.5 | 0.8777 | 0.9646 | 134400 | 0.165 | 385652.1 | high |
| low-rank hidden 128 0.5 + recover | 0.8681 | 0.9165 | 134400 | 0.170 | 366115.0 | high |
| low-rank hidden 128 0.25 | 0.8497 | 0.9081 | 76032 | 0.113 | 553138.1 | low |
| low-rank hidden 128 0.25 + recover | 0.8619 | 0.9096 | 76032 | 0.114 | 558218.5 | low |
| low-rank hidden 64 0.5 | 0.8793 | 0.9679 | 214272 | 0.239 | 263147.9 | high |
| low-rank hidden 64 0.5 + recover | 0.8797 | 0.9445 | 214272 | 0.243 | 260288.6 | high |
| low-rank hidden 64 0.25 | 0.8583 | 0.9261 | 208128 | 0.233 | 268900.5 | medium |
| low-rank hidden 64 0.25 + recover | 0.8811 | 0.9445 | 208128 | 0.234 | 266621.7 | medium |
| low-rank classifier 0.5 | 0.5827 | 0.6021 | 217828 | 0.241 | 260540.6 | low |
| low-rank classifier 0.5 + recover | 0.8705 | 0.9199 | 217828 | 0.243 | 255304.8 | low |
| low-rank classifier 0.25 | 0.4298 | 0.4306 | 217384 | 0.240 | 263310.2 | low |
| low-rank classifier 0.25 + recover | 0.7619 | 0.7858 | 217384 | 0.242 | 259655.6 | low |

## Pairs

| Layer | Method | Fraction | Plain | Recovered | Label |
| --- | --- | ---: | ---: | ---: | --- |
| hidden 128 | prune | 0.1 | 0.8782 | 0.8870 | high |
| hidden 128 | prune | 0.2 | 0.8657 | 0.8809 | medium |
| hidden 128 | prune | 0.3 | 0.7938 | 0.8845 | medium |
| hidden 64 | prune | 0.1 | 0.8830 | 0.8826 | high |
| hidden 64 | prune | 0.2 | 0.8638 | 0.8821 | medium |
| hidden 64 | prune | 0.3 | 0.8543 | 0.8814 | medium |
| hidden 128 | low-rank | 0.5 | 0.8777 | 0.8681 | high |
| hidden 128 | low-rank | 0.25 | 0.8497 | 0.8619 | low |
| hidden 64 | low-rank | 0.5 | 0.8793 | 0.8797 | high |
| hidden 64 | low-rank | 0.25 | 0.8583 | 0.8811 | medium |
| classifier | low-rank | 0.5 | 0.5827 | 0.8705 | low |
| classifier | low-rank | 0.25 | 0.4298 | 0.7619 | low |

## Reading

The floor stayed at 0.8739.

Recovery of low-rank hidden 128 at 0.5 moved accuracy from 0.8777 to 0.8681, below the floor. The label stays high because the unrecovered row clears it.

High: prune hidden 128 at 0.1; prune hidden 64 at 0.1; low-rank hidden 128 at 0.5; low-rank hidden 64 at 0.5.

Medium: prune hidden 128 at 0.2; prune hidden 128 at 0.3; prune hidden 64 at 0.2; prune hidden 64 at 0.3; low-rank hidden 64 at 0.25.

Low: low-rank hidden 128 at 0.25; low-rank classifier at 0.5; low-rank classifier at 0.25.


## Limitations

This is one frozen MLP, one dataset, and one serial CPU timing of the whole network. The timed loop reported BLAS threads openblas=1. A layer's multiply-add share is a property of its shape. The throughput column is what happened when the converted network ran. Recovery is 400 Adam steps, extra optimization the baseline did not receive. The version-1 report is a different grid, both hidden layers together, and this note does not replace it.
