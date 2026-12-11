# PyTorch parity

The NumPy network is still the one this lab converts and measures. PyTorch is a second implementation of the same stack, used to ask whether the from-scratch math is quietly wrong.

The copy is float64, the same width, ReLU on the hidden layers only, and mean cross-entropy on the logits. Its weights are copied out of the NumPy arrays. Its minibatches come from `minibatch_indices`, the same function and the same seed the NumPy trainer uses. Adam uses the same learning rate, betas, and epsilon.

## One shared batch of the trained baseline

The frozen seed-0 checkpoint was scored on the first 128 test images, in both implementations.

- NumPy loss 0.329842
- PyTorch loss 0.329842
- Largest absolute difference among every weight gradient and every bias gradient: \(1.11 \times 10^{-16}\)

That gap is one unit in the last place of a float64 value. The backward pass agrees with PyTorch on the real trained weights, not only on a toy network.

## A matched training run

PyTorch was then trained from the same initialization for 12 epochs. The printed train loss, train accuracy, validation loss, and validation accuracy match the NumPy table in [module 1.10](10-training.md) at every reported digit. Both runs restore epoch 11. Both report test loss 0.3352 and test accuracy **0.8827**.

The fast tests that stay in `pytest` check a smaller version of the same claim: identical logits, identical gradients, and four shared Adam steps, each within absolute error \(10^{-8}\). The full Fashion-MNIST comparison is `python -m nef.parity`.
