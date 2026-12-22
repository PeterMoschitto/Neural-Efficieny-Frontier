# Learning notes

Each module is a derivation, the code that follows it, and a test that fails if the derivation is wrong. Notes stay in this directory. The implementation stays in `src/nef`.

| Module | Topic | Status |
| --- | --- | --- |
| 1.1 | [One neuron](01-neuron.md) | written |
| 1.2 | [Weights as matrices](02-matrices.md) | written |
| 1.3 | [This MLP architecture](03-architecture.md) | written |
| 1.4 | [Activation functions](04-activations.md) | written |
| 1.5 | [Forward propagation](05-forward.md) | written |
| 1.6 | [Loss](06-loss.md) | written |
| 1.7 | [Gradients and the chain rule](07-chain-rule.md) | written |
| 1.8 | [Backpropagation](08-backprop.md) | written |
| 1.9 | [Gradient descent and Adam](09-optimizers.md) | written |
| 1.10 | [Train and freeze the checkpoint](10-training.md) | written |
| — | [PyTorch parity](11-pytorch.md) | written |
| — | [Conversion](12-conversion.md) | written |
| — | [Benchmark](13-benchmark.md) | written |
| — | [Layer sensitivity](14-layer-sensitivity.md) | written |
| — | [PyTorch runtime](15-pytorch-runtime.md) | written |
| — | [GPU protocol](16-gpu-protocol.md) | written |
| — | [Patch transformer](17-transformer.md) | written |
| — | [Transformer PyTorch runtime](18-transformer-pytorch-runtime.md) | written |
| — | [Transformer head plus FFN prune](19-transformer-head-ffn-prune.md) | written |
| — | [Transformer combination grid under PyTorch](20-transformer-pytorch-combined-grid.md) | written |
| — | [Transformer longer recovery](21-transformer-longer-recovery.md) | written |
| — | [Transformer longer recovery under PyTorch](22-transformer-longer-recovery-runtime.md) | written |
| — | [Transformer sensitivity](23-transformer-sensitivity.md) | written |
| — | [Transformer sensitivity under PyTorch](24-transformer-sensitivity-runtime.md) | written |
| — | [Transformer block-0 head recovery](25-transformer-block0-head-recovery.md) | written |
| — | [Transformer block-0 head recovery under PyTorch](26-transformer-block0-head-recovery-runtime.md) | written |
| — | [Transformer block-0 head plus block-1 FFN prune](27-transformer-block0-head-block1-ffn.md) | written |
| — | [Transformer mixed-site rows under PyTorch](28-transformer-block0-head-block1-ffn-runtime.md) | written |
| — | [Transformer block-1 head plus block-1 FFN prune](29-transformer-block1-head-block1-ffn.md) | written |
| — | [Transformer same-block rows under PyTorch](30-transformer-block1-head-block1-ffn-runtime.md) | written |
| — | [Transformer block-0 head plus block-0 FFN prune](31-transformer-block0-head-block0-ffn.md) | written |
| — | [Transformer block-0 same-block rows under PyTorch](32-transformer-block0-head-block0-ffn-runtime.md) | written |
| — | [Transformer block-1 head plus block-0 FFN prune](33-transformer-block1-head-block0-ffn.md) | written |
| — | [Transformer block-1 head plus block-0 FFN rows under PyTorch](34-transformer-block1-head-block0-ffn-runtime.md) | written |
| — | [Transformer combination longer recovery](35-transformer-combination-longer-recovery.md) | written |
| — | [Transformer combination longer recovery under PyTorch](36-transformer-combination-longer-recovery-runtime.md) | written |
| — | [Transformer GPU protocol](37-transformer-gpu.md) | written |
| — | [Transformer INT8 of the floor choice](38-transformer-int8-choice.md) | written |
| — | [Transformer INT8 of the floor choice under PyTorch](39-transformer-int8-choice-runtime.md) | written |
| — | [Transformer low-rank of the floor choice](40-transformer-lowrank-choice.md) | written |
| — | [Transformer low-rank of the floor choice under PyTorch](41-transformer-lowrank-choice-runtime.md) | written |

Modules 1.1 through 1.10 are implemented. A float64 PyTorch copy reproduces the seed-0 test accuracy of 0.8827. INT8, structured pruning, and low-rank factorization have been timed on that checkpoint. The measured table and the frontier plot are in [the version-1 report](../report/v1-fashion-mnist.md). One-layer sensitivity has been measured. The same version-1 grid has also been timed under NumPy and PyTorch in one process; both pick prune 30% + recover. The GPU protocol is implemented; the cloud host published a no-CUDA status note rather than inventing device timings. A tiny Fashion-MNIST patch transformer reuses the quality-floor protocol, including explicit FFN factors, a scaled INT8 path, and attention-head pruning; see [docs/specs/transformer.md](../specs/transformer.md), [docs/specs/transformer-ffn-factors.md](../specs/transformer-ffn-factors.md), [docs/specs/transformer-int8-scaled.md](../specs/transformer-int8-scaled.md), [docs/specs/transformer-head-prune.md](../specs/transformer-head-prune.md), and [docs/specs/transformer-head-ffn-prune.md](../specs/transformer-head-ffn-prune.md). The same transformer grid has also been timed under NumPy and PyTorch in one process; both pick ffn prune 30% + recover. Spec: [docs/specs/transformer-pytorch-runtime.md](../specs/transformer-pytorch-runtime.md). Combining head prune with FFN prune 30% is faster after recovery and still misses the floor. The dual-kernel re-time of that current grid is [docs/specs/transformer-pytorch-combined-grid.md](../specs/transformer-pytorch-combined-grid.md); both runtimes still pick ffn prune 30% + recover. An 800-step recovery of the two near misses is [docs/specs/transformer-longer-recovery.md](../specs/transformer-longer-recovery.md). The dual-kernel re-time of those rows is [docs/specs/transformer-longer-recovery-runtime.md](../specs/transformer-longer-recovery-runtime.md); both runtimes pick the 800-step combined row. One-site transformer sensitivity is [docs/specs/transformer-sensitivity.md](../specs/transformer-sensitivity.md): block 1 can lose 30% of its FFN and still clear the floor with no recovery, while block 0 needs recovery for that cut. The dual-kernel re-time of those rows is [docs/specs/transformer-sensitivity-runtime.md](../specs/transformer-sensitivity-runtime.md); both runtimes assign the same labels. An 800-step recovery of the block-0 head miss is [docs/specs/transformer-block0-head-recovery.md](../specs/transformer-block0-head-recovery.md); that row clears the floor and stays slower than `ffn prune 30% + recover`. The dual-kernel re-time of those rows is [docs/specs/transformer-block0-head-recovery-runtime.md](../specs/transformer-block0-head-recovery-runtime.md); both runtimes pick `ffn prune 30% + recover`. Combining that block-0 head drop with a 30% prune of the block-1 FFN is [docs/specs/transformer-block0-head-block1-ffn.md](../specs/transformer-block0-head-block1-ffn.md); after 400 recovery steps the combination clears the floor and stays slower than `ffn prune 30% + recover`. The dual-kernel re-time of those rows is [docs/specs/transformer-block0-head-block1-ffn-runtime.md](../specs/transformer-block0-head-block1-ffn-runtime.md); both runtimes pick `ffn prune 30% + recover`. Combining the block-1 head drop with a 30% prune of the block-1 FFN is [docs/specs/transformer-block1-head-block1-ffn.md](../specs/transformer-block1-head-block1-ffn.md); after 400 recovery steps the combination clears the floor and stays slower than `ffn prune 30% + recover`. The dual-kernel re-time of those rows is [docs/specs/transformer-block1-head-block1-ffn-runtime.md](../specs/transformer-block1-head-block1-ffn-runtime.md); both runtimes pick `ffn prune 30% + recover`. Combining the block-0 head drop with a 30% prune of the block-0 FFN is [docs/specs/transformer-block0-head-block0-ffn.md](../specs/transformer-block0-head-block0-ffn.md); after 400 recovery steps the combination scores 0.8648 and still misses the floor. The dual-kernel re-time of those rows is [docs/specs/transformer-block0-head-block0-ffn-runtime.md](../specs/transformer-block0-head-block0-ffn-runtime.md); both runtimes pick `ffn prune 30% + recover`. Combining the block-1 head drop with a 30% prune of the block-0 FFN is [docs/specs/transformer-block1-head-block0-ffn.md](../specs/transformer-block1-head-block0-ffn.md); after 400 recovery steps the combination scores 0.8642 and still misses the floor. The dual-kernel re-time of those rows is [docs/specs/transformer-block1-head-block0-ffn-runtime.md](../specs/transformer-block1-head-block0-ffn-runtime.md); both runtimes pick `ffn prune 30% + recover`. An 800-step recovery of the two combination misses is [docs/specs/transformer-combination-longer-recovery.md](../specs/transformer-combination-longer-recovery.md); both 800-step rows clear the floor and stay slower than `ffn prune 30% + recover`. The dual-kernel re-time of those rows is [docs/specs/transformer-combination-longer-recovery-runtime.md](../specs/transformer-combination-longer-recovery-runtime.md); both runtimes pick `ffn prune 30% + recover`. The transformer GPU protocol is [docs/specs/transformer-gpu.md](../specs/transformer-gpu.md); the cloud host published a no-CUDA status note rather than inventing device timings. INT8 of the floor choice is [docs/specs/transformer-int8-choice.md](../specs/transformer-int8-choice.md); both INT8 paths clear the floor, and scaled INT8 is faster than the float choice in that NumPy run. The dual-kernel re-time is [docs/specs/transformer-int8-choice-runtime.md](../specs/transformer-int8-choice-runtime.md); both runtimes pick dequant INT8. Low-rank of the floor choice is [docs/specs/transformer-lowrank-choice.md](../specs/transformer-lowrank-choice.md); both factor fractions miss the floor without post-factor recovery, so that NumPy run keeps the float recovered prune. The dual-kernel re-time is [docs/specs/transformer-lowrank-choice-runtime.md](../specs/transformer-lowrank-choice-runtime.md); both runtimes keep that float choice, and the NumPy-only low-rank speed win does not survive.
