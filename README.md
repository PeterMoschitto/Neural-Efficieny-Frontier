# Neural Efficiency Frontier

This lab trains a small neural network from scratch, converts frozen copies of it, and measures which conversions keep the network's behavior while changing what inference costs.

The question for version 1 is narrow. Given one multilayer perceptron trained on Fashion-MNIST, which of a fixed set of conversions still reaches 99% of that network's test accuracy, and which of those is fastest in NumPy on CPU?

Three results stay labeled separately:

- **Theoretical efficiency** is parameter count, stored bytes, and the FLOPs of the matrix multiplies.
- **Practical efficiency** is measured latency and throughput on a stated runtime. Version 1's runtime is NumPy on CPU. A smaller matrix is not treated as a faster program.
- **Model quality** is test accuracy and agreement with the frozen baseline's predictions. The quality floor is relative to that baseline.

Version 1 uses published conversions: INT8 weights, structured pruning, and low-rank factorization. It does not implement comparison-based compute.

## What is implemented

Modules 1.1 through 1.10, plus a PyTorch witness. The network trains from scratch on Fashion-MNIST: backprop through every layer, minibatch SGD, Adam, and a frozen checkpoint. The seed-0 run restored epoch 11 and reached test accuracy 0.8827. That accuracy is the quality baseline, not a speed measurement. A float64 PyTorch copy, started from the same weights and the same minibatches, produces the same test accuracy, and on one shared batch its gradients differ from NumPy by about \(10^{-16}\). The derivations, the epoch table, and the conversion results are in [docs/learning](docs/learning/README.md). On this fixed grid, INT8 keeps test accuracy at 0.8825 and stores the weights in about one eighth of the bytes, without changing the FLOP count. Pruning by 30% and then taking 400 Adam steps is the smallest FLOP count that still holds 99% of the baseline accuracy. Half-rank factorization cuts more FLOPs and, with the same 400 steps, does not clear that floor. Benchmarking latency is still ahead.

```text
src/nef/nn/         network primitives, starting with one neuron
src/nef/data/       Fashion-MNIST, when training starts
src/nef/convert/    INT8, structured pruning, low-rank
src/nef/bench/      one measurement protocol for every config
src/nef/frontier/   Pareto plot and the quality-floor choice
docs/learning/      derivations, one file per module
docs/report/        the version-1 writeup, after a real run
experiments/runs/   gitignored outputs
```

## Train the baseline

```bash
python -m nef.train
```

The command downloads Fashion-MNIST into `data/` and writes `experiments/runs/fashion-mnist-baseline.npz`. Both paths are gitignored. The run uses seed 0, Adam at learning rate `0.001`, batches of 128, and a 5,000-image validation holdout. Test images are scored once, after the best validation weights are restored.

## Convert the baseline

```bash
python -m nef.convert
```

This reads the frozen checkpoint and prints one row per configuration: INT8, structured pruning at 10/20/30%, low-rank at half and quarter, the 400-step recovery rows, and a few combinations. The test set is scored after those choices are fixed.

## Check the baseline against PyTorch

```bash
pip install -e ".[parity]"
python -m nef.parity
```

This loads the frozen checkpoint, compares gradients on the first 128 test images, and trains the float64 PyTorch copy for the same 12 epochs. PyTorch is not imported by the NumPy trainer.

## Run the tests

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

PyTorch and Matplotlib are optional extras (`parity`, `plot`). The neuron tests need NumPy and pytest only.
