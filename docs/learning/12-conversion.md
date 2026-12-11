# Conversion of the frozen baseline

The seed-0 checkpoint is the baseline. Every row below is a new network built from a copy of those weights. The checkpoint file is not modified.

Three conversions:

- **INT8, weight-only, symmetric, per output unit.** The scale of a row is its largest absolute weight divided by 127. Codes lie in \(-127..127\), so zero is exact. Biases stay float64. Activations stay float64. `dequant` multiplies the codes by the scale and then does the ordinary float matmul. `scaled` multiplies the float activation by the codes, sums in float64, and applies the scale after the sum. A float activation has no exact integer product, so that sum is not an int32 accumulator. The int32 accumulator is used only when the activation itself is an integer array, which Fashion-MNIST pixels are not.
- **Structured pruning.** Each ReLU unit is scored by the L2 norm of the weights that read it. The smallest scores are deleted, and both the layer that produced the unit and the next layer's input are copied into smaller matrices. The fraction removed is `floor(fraction * width)`. The 10 class outputs stay.
- **Low-rank factorization.** Each weight matrix keeps `floor(fraction * min(out, in))` singular components, at least one, and only when that is smaller than the matrix. One map becomes two thin maps with no ReLU between them. The original activation stays on the second factor, and so does the bias.

Recovery is 400 Adam steps at learning rate \(10^{-3}\), batch size 128, seed 0, on the 55,000 training images. The same cap is used for every recovered row. It was not chosen by looking at the test set. Those 400 steps are extra optimization the baseline did not receive, so a recovered network can beat the baseline for that reason. The rows without recovery are the conversion by itself.

The 99% floor relative to the baseline test accuracy is \(0.99 \times 0.8827 = 0.8739\). FLOPs count the multiply-adds that the factored or pruned shapes actually perform. Bytes are the stored parameters. Neither column is a measured latency.

| Config | Params | Bytes | FLOPs | Val acc | Test acc | Agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 109386 | 875088 | 218368 | 0.8860 | 0.8827 | 1.0000 |
| int8 dequant | 109386 | 112416 | 218368 | 0.8858 | 0.8825 | 0.9968 |
| int8 scaled | 109386 | 112416 | 218368 | 0.8858 | 0.8825 | 0.9968 |
| prune 10% | 98436 | 787488 | 196504 | 0.8820 | 0.8783 | 0.9511 |
| prune 10% + recover | 98436 | 787488 | 196504 | 0.8878 | 0.8841 | 0.9411 |
| prune 20% | 86793 | 694344 | 173256 | 0.8564 | 0.8515 | 0.9013 |
| prune 20% + recover | 86793 | 694344 | 173256 | 0.8876 | 0.8853 | 0.9454 |
| prune 30% | 75205 | 601640 | 150120 | 0.8036 | 0.8013 | 0.8423 |
| prune 30% + recover | 75205 | 601640 | 150120 | 0.8838 | 0.8819 | 0.9412 |
| low-rank 0.5 | 65185 | 521480 | 129764 | 0.5652 | 0.5635 | 0.5779 |
| low-rank 0.5 + recover | 65185 | 521480 | 129764 | 0.8486 | 0.8469 | 0.8787 |
| low-rank 0.25 | 32656 | 261248 | 64808 | 0.4282 | 0.4293 | 0.4311 |
| low-rank 0.25 + recover | 32656 | 261248 | 64808 | 0.7058 | 0.6953 | 0.7140 |
| prune 20% + low-rank 0.5 | 49824 | 398592 | 99154 | 0.5746 | 0.5712 | 0.5830 |
| prune 20% + low-rank 0.5 + recover | 49824 | 398592 | 99154 | 0.8474 | 0.8429 | 0.8789 |
| int8 of prune 20% + recover | 86793 | 89268 | 173256 | 0.8872 | 0.8853 | 0.9459 |
| int8 of low-rank 0.5 + recover | 65185 | 69730 | 129764 | 0.8484 | 0.8468 | 0.8796 |

## What the table says

INT8 changes storage and almost nothing else. Test accuracy moves from 0.8827 to 0.8825, and 99.68% of test images keep the baseline's predicted class. Bytes fall from 875088 to 112416 because the big matrices are int8 while the scales and biases stay float64. The FLOP count does not change. The two execution paths agree to the digits reported here.

Pruning does change the FLOP count, because the matrices are physically smaller. Removing 10% of each hidden layer still clears the floor with no fine-tune (0.8783). Removing 20% or 30% does not, until the 400 recovery steps. After those steps, 30% pruning is the smallest FLOP count that still clears 0.8739: 150120 FLOPs against the baseline's 218368, at test accuracy 0.8819.

Agreement and accuracy are not the same quality. Prune 10% plus recovery scores 0.8841, above the baseline, while agreeing with the baseline on only 94.11% of test images. Some of the extra correct answers are images the baseline got wrong.

Low-rank at half the smaller dimension cuts FLOPs further, to 129764, and the model falls to 0.5635. The same 400 steps bring it back to 0.8469, which is still under the floor. Quarter rank remains at 0.6953 after recovery. A rank constraint changes every direction in the matrix. Deleting a few units leaves the surviving units' weights intact. The short recovery is enough for the second and not for the first.

Stacking them behaves the same way. INT8 applied after a recovered 20% prune keeps that row's accuracy and stores it in 89268 bytes. INT8 applied after recovered half-rank keeps the half-rank accuracy, including its miss of the floor. Prune 20% followed by half-rank, then 400 steps, ends at 0.8429.

Nothing here is a latency. A smaller FLOP count or a smaller file can still be a slower NumPy program. That measurement is the next slice: one timing protocol, the Pareto plot, and the choice of the fastest configuration that stays above the floor.
