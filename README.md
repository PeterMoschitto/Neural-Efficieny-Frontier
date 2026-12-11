# Neural Efficiency Frontier

This lab trains a small neural network from scratch, converts frozen copies of it, and measures which conversions keep the network's behavior while changing what inference costs.

The question for version 1 is narrow. Given one multilayer perceptron trained on Fashion-MNIST, which of a fixed set of conversions still reaches 99% of that network's test accuracy, and which of those is fastest in NumPy on CPU?

Three results stay labeled separately:

- **Theoretical efficiency** is parameter count, stored bytes, and the FLOPs of the matrix multiplies.
- **Practical efficiency** is measured latency and throughput on a stated runtime. Version 1's runtime is NumPy on CPU. A smaller matrix is not treated as a faster program.
- **Model quality** is test accuracy and agreement with the frozen baseline's predictions. The quality floor is relative to that baseline.

Version 1 uses published conversions: INT8 weights, structured pruning, and low-rank factorization. It does not implement comparison-based compute.

## What is implemented

Modules 1.1 through 1.7. One neuron, a linear layer \(Y = X W^{\mathsf T} + b\), the 784→128→64→10 Fashion-MNIST MLP, ReLU, a stable softmax, mean cross-entropy, and the local gradients of one linear layer, of ReLU, and of softmax cross-entropy. The derivations are in [docs/learning](docs/learning/README.md). The parameters are not trained yet, and no image has been loaded. Conversion and benchmarking are still empty packages.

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

## Run the tests

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

PyTorch and Matplotlib are optional extras (`parity`, `plot`). The neuron tests need NumPy and pytest only.
