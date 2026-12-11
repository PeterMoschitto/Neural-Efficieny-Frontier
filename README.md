# Neural Efficiency Frontier

A from-scratch ML-systems lab: train one Fashion-MNIST network, convert frozen copies, and measure which conversions keep quality while changing inference cost.

This GitHub repository is built in staged pull requests that match the lab's build order:

1. Scaffold and a single neuron
2. Forward pass, loss, and local gradients
3. Training and the frozen baseline
4. PyTorch float64 parity
5. INT8, structured pruning, and low-rank conversions
6. Timing protocol, Pareto frontier, and quality-floor choice
7. Layer sensitivity
8. NumPy versus PyTorch runtime comparison
9. Review web app

Python package lives under `src/nef/`. Derivations are in `docs/learning/`. Measured reports are in `docs/report/`.
