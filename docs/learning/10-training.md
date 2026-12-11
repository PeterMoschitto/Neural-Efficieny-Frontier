# 1.10 Train and freeze the checkpoint

The baseline is one seeded run of the 784→128→64→10 network. After this run the weights are fixed. Later conversions copy them. They do not continue Adam from the saved moments, because the file does not contain moments.

## Data

Fashion-MNIST has 60,000 training images and 10,000 test images. Each image is 28×28, flattened to 784 pixels, and divided by 255 so the inputs lie in \([0, 1]\). The ten classes are balanced: 6,000 training images each.

Validation is 5,000 images, 500 from each class. Within a class, those 500 are the last examples in file order. The other 55,000 train. The test set is not used to stop training or to pick a learning rate. It is scored once, on the restored weights.

## Loop

Seed 0 initializes the weights and, separately, the shuffle of each training epoch. The optimizer is Adam with learning rate \(10^{-3}\), \(\beta_1 = 0.9\), \(\beta_2 = 0.999\), \(\epsilon = 10^{-8}\). Minibatches are 128 images. Training loss in the table is the mean cross-entropy of the batches in that epoch. Accuracy is a full pass after the epoch. The run is allowed 12 epochs and restores the epoch with the highest validation accuracy. Patience is 3, and epoch 12 was only the first epoch that failed to improve, so the run used the full budget. The best validation accuracy was epoch 11.

The command is:

```bash
python -m nef.train
```

It writes `experiments/runs/fashion-mnist-baseline.npz`. That file is gitignored. The table below is the record of the seed-0 run.

## Measured quality

These numbers are classification quality on this run. They are not a latency, throughput, or energy result.

| Epoch | Train loss | Train accuracy | Val loss | Val accuracy |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.5495 | 0.8358 | 0.4495 | 0.8352 |
| 2 | 0.3969 | 0.8610 | 0.4068 | 0.8482 |
| 3 | 0.3527 | 0.8765 | 0.3620 | 0.8680 |
| 4 | 0.3266 | 0.8879 | 0.3462 | 0.8734 |
| 5 | 0.3079 | 0.8908 | 0.3375 | 0.8722 |
| 6 | 0.2948 | 0.9033 | 0.3179 | 0.8830 |
| 7 | 0.2758 | 0.8998 | 0.3402 | 0.8792 |
| 8 | 0.2693 | 0.9050 | 0.3271 | 0.8838 |
| 9 | 0.2602 | 0.9104 | 0.3327 | 0.8804 |
| 10 | 0.2486 | 0.9122 | 0.3224 | 0.8840 |
| 11 | 0.2415 | 0.9183 | 0.3204 | 0.8860 |
| 12 | 0.2339 | 0.9190 | 0.3249 | 0.8858 |

Restored weights: epoch 11. Test loss 0.3352. Test accuracy **0.8827**.

An untrained uniform guess over 10 classes has loss \(\ln 10 \approx 2.30\) and accuracy 0.10. The trained network is far from that, and it is also not a published leaderboard entry. 0.8827 is the baseline every later conversion has to retain 99% of, which means test accuracy at least \(0.99 \times 0.8827\).
