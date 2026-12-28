# Neural Efficiency Frontier

This lab trains a small neural network from scratch, converts frozen copies of it, and measures which conversions keep the network's behavior while changing what inference costs.

The question for version 1 is narrow. Given one multilayer perceptron trained on Fashion-MNIST, which of a fixed set of conversions still reaches 99% of that network's test accuracy, and which of those is fastest in NumPy on CPU? On the measured run, that choice is pruning 30% of each hidden layer and then taking 400 Adam steps: test accuracy 0.8819, throughput 342569.4 examples per second.

The same protocol on a tiny patch transformer has a separate choice. The synthesis run times the published 400-step choice and the later rows that already beat it on both NumPy and PyTorch. Both runtimes choose `int8 of head prune 1 + ffn prune 30% + recover 800`, test accuracy 0.8685, at 3844.0 examples per second on NumPy and 12970.5 on PyTorch. The floor is 0.8657. The published transformer table keeps its 400-step choice, `ffn prune 30% + recover`. The plan is [docs/plan.md](docs/plan.md). The measured note is [docs/report/transformer-choice-synthesis.md](docs/report/transformer-choice-synthesis.md).

A repeat run timed those seven rows over 14 rounds in a balanced order. The combined head-and-FFN prune stayed ahead of every other candidate on both runtimes: its leader was 2.12% faster than `ffn prune 30% + recover` on NumPy and 15.16% faster on PyTorch. The INT8 and float versions of that row differed by less than 0.1%. NumPy could not distinguish them, and PyTorch measured the float version 0.07% faster. The repeat run therefore does not confirm a single transformer choice. `head prune 1 + ffn prune 30% + recover 800` is the only row in both top groups. The measured note is [docs/report/transformer-choice-repeat.md](docs/report/transformer-choice-repeat.md).

Three results stay labeled separately:

- **Theoretical efficiency** is parameter count, stored bytes, and the FLOPs of the matrix multiplies.
- **Practical efficiency** is measured latency and throughput on a stated runtime. Version 1's runtime is NumPy on CPU. A smaller matrix is not treated as a faster program.
- **Model quality** is test accuracy and agreement with the frozen baseline's predictions. The quality floor is relative to that baseline.

Version 1 uses published conversions: INT8 weights, structured pruning, and low-rank factorization. It does not implement comparison-based compute.

## What is implemented

Modules 1.1 through 1.10, plus a PyTorch witness. The network trains from scratch on Fashion-MNIST: backprop through every layer, minibatch SGD, Adam, and a frozen checkpoint. The seed-0 run restored epoch 11 and reached test accuracy 0.8827. That accuracy is the quality baseline, not a speed measurement. A float64 PyTorch copy, started from the same weights and the same minibatches, produces the same test accuracy, and on one shared batch its gradients differ from NumPy by about \(10^{-16}\). The derivations, the epoch table, and the conversion results are in [docs/learning](docs/learning/README.md). On this fixed grid, INT8 keeps test accuracy at 0.8825 and stores the weights in about one eighth of the bytes, without changing the FLOP count. Timed on one OpenBLAS thread, that smaller file was slower than the float baseline when the scale was applied after the product, and within 5% of the baseline when the weights were expanded back to float first. Pruning by 30% and then taking 400 Adam steps is the smallest FLOP count that still holds 99% of the baseline accuracy, and on this run it was also the fastest configuration that cleared the floor: 342569.4 examples per second against the baseline's 260309.4, at test accuracy 0.8819. Half-rank factorization cuts more FLOPs and, with the same 400 steps, does not clear that floor. The table and the plot are in [docs/report/v1-fashion-mnist.md](docs/report/v1-fashion-mnist.md).

```text
src/nef/nn/         network primitives, starting with one neuron
src/nef/data/       Fashion-MNIST, when training starts
src/nef/convert/    INT8, structured pruning, low-rank
src/nef/bench/      one measurement protocol for every config
src/nef/frontier/   Pareto plot and the quality-floor choice
src/nef/gpu/        CUDA timing, VRAM, NVML utilization and energy
src/nef/transformer/ tiny Fashion-MNIST patch transformer
web/                review app for the published measurements
docs/learning/      derivations, one file per module
docs/report/        the version-1 measurement and frontier plot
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

## Time the same configurations

```bash
pip install -e ".[plot]"
python -m nef.bench --quality-floor 0.99 --objective throughput --publish docs/report
```

Accuracy and agreement use the full test set. Latency uses one batch of 64 images, after discarded warmup, with BLAS pinned to one thread when the runtime allows it. The command writes `experiments/runs/frontier/` and, with `--publish`, refreshes `docs/report/v1-fashion-mnist.md` and `docs/report/frontier.png`. The choice is the highest throughput among rows at or above 99% of the baseline accuracy. The floor is not lowered when none qualify.

## See which layer can be shrunk

```bash
python -m nef.sensitivity --quality-floor 0.99 --publish docs/report
```

This changes one layer at a time. Hidden 128 and hidden 64 are pruned at 10%, 20%, and 30%. All three layers are factored at half rank and quarter rank. Each conversion is also reported after the same 400 recovery steps. The classifier is not pruned. The command re-scores the checkpoint and stops if that accuracy is not 0.8827 within 0.0001. Labels are high, medium, or low from the floor. The measured note is [docs/report/layer-sensitivity.md](docs/report/layer-sensitivity.md).

## Time the same grid under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.runtime --quality-floor 0.99 --publish docs/report
```

This reuses the version-1 conversion grid. For each configuration it scores and times NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12. Each runtime picks the fastest row above the floor. The measured note is [docs/report/pytorch-runtime.md](docs/report/pytorch-runtime.md).

## Train the patch transformer

```bash
python -m nef.transformer.train
python -m nef.transformer.bench --quality-floor 0.99 --publish docs/report
```

This builds a tiny 2-block, 4-head patch transformer on the same Fashion-MNIST split, freezes `experiments/runs/fashion-mnist-transformer.npz`, then times FFN prune, explicit FFN low-rank factors, INT8 dequant, INT8 scaled, attention-head prune, head prune combined with FFN prune, and recovery under a floor of 99% of that transformer's own test accuracy. Specs: [docs/specs/transformer.md](docs/specs/transformer.md), [docs/specs/transformer-ffn-factors.md](docs/specs/transformer-ffn-factors.md), [docs/specs/transformer-int8-scaled.md](docs/specs/transformer-int8-scaled.md), [docs/specs/transformer-head-prune.md](docs/specs/transformer-head-prune.md), and [docs/specs/transformer-head-ffn-prune.md](docs/specs/transformer-head-ffn-prune.md).

## Time the transformer grid under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.runtime --quality-floor 0.99 --publish docs/report
```

This reuses the published transformer conversion grid, including head prune combined with FFN prune. For each configuration it scores and times NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12. Each runtime picks the fastest row above 99% of this transformer's own baseline. The measured note is [docs/report/transformer-pytorch-runtime.md](docs/report/transformer-pytorch-runtime.md). Spec: [docs/specs/transformer-pytorch-combined-grid.md](docs/specs/transformer-pytorch-combined-grid.md).

## Recover two transformer near misses for 800 steps

```bash
python -m nef.transformer.longer_recovery --quality-floor 0.99 --publish docs/report
```

This keeps the frozen transformer and the 0.8657 floor. It re-times `ffn prune 30% + recover` at 400 steps, then recovers `head prune 1` and `head prune 1 + ffn prune 30%` for 800 steps. The measured note is [docs/report/transformer-longer-recovery.md](docs/report/transformer-longer-recovery.md). Spec: [docs/specs/transformer-longer-recovery.md](docs/specs/transformer-longer-recovery.md). The 400-step transformer table is unchanged.

## Time the 800-step rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.longer_recovery_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the six longer-recovery rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the longer-recovery note. The measured note is [docs/report/transformer-longer-recovery-runtime.md](docs/report/transformer-longer-recovery-runtime.md). Spec: [docs/specs/transformer-longer-recovery-runtime.md](docs/specs/transformer-longer-recovery-runtime.md).

## Shrink one transformer site at a time

```bash
python -m nef.transformer.sensitivity --quality-floor 0.99 --publish docs/report
```

This changes one FFN block, or the heads of one block, and leaves the other block as it was in the frozen checkpoint. Each pair is labeled high, medium, or low against the 0.8657 floor. The measured note is [docs/report/transformer-sensitivity.md](docs/report/transformer-sensitivity.md). Spec: [docs/specs/transformer-sensitivity.md](docs/specs/transformer-sensitivity.md). The published transformer choice is unchanged.

## Time the sensitivity rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.sensitivity_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the 17 one-site rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the sensitivity note. The measured note is [docs/report/transformer-sensitivity-runtime.md](docs/report/transformer-sensitivity-runtime.md). Spec: [docs/specs/transformer-sensitivity-runtime.md](docs/specs/transformer-sensitivity-runtime.md).

## Recover the block-0 head miss for 800 steps

```bash
python -m nef.transformer.block0_head_recovery --quality-floor 0.99 --publish docs/report
```

This keeps the frozen transformer and the 0.8657 floor. It re-times `ffn prune 30% + recover` at 400 steps, then recovers `block 0 head prune 1` for 400 and 800 steps. The measured note is [docs/report/transformer-block0-head-recovery.md](docs/report/transformer-block0-head-recovery.md). Spec: [docs/specs/transformer-block0-head-recovery.md](docs/specs/transformer-block0-head-recovery.md). The 400-step transformer table is unchanged.

## Time the block-0 recovery rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.block0_head_recovery_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the four block-0 head recovery rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the block-0 head recovery note. The measured note is [docs/report/transformer-block0-head-recovery-runtime.md](docs/report/transformer-block0-head-recovery-runtime.md). Spec: [docs/specs/transformer-block0-head-recovery-runtime.md](docs/specs/transformer-block0-head-recovery-runtime.md).

## Combine the block-0 head drop with the block-1 FFN prune

```bash
python -m nef.transformer.block0_head_block1_ffn --quality-floor 0.99 --publish docs/report
```

This keeps the frozen transformer and the 0.8657 floor. It drops one head in block 0, prunes 30% of the block-1 FFN, and recovers for 400 steps. The measured note is [docs/report/transformer-block0-head-block1-ffn.md](docs/report/transformer-block0-head-block1-ffn.md). Spec: [docs/specs/transformer-block0-head-block1-ffn.md](docs/specs/transformer-block0-head-block1-ffn.md). The 400-step transformer table is unchanged.

## Time the mixed-site rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.block0_head_block1_ffn_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the six mixed-site rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the mixed-site note. The measured note is [docs/report/transformer-block0-head-block1-ffn-runtime.md](docs/report/transformer-block0-head-block1-ffn-runtime.md). Spec: [docs/specs/transformer-block0-head-block1-ffn-runtime.md](docs/specs/transformer-block0-head-block1-ffn-runtime.md).

## Combine the block-1 head drop with the block-1 FFN prune

```bash
python -m nef.transformer.block1_head_block1_ffn --quality-floor 0.99 --publish docs/report
```

This keeps the frozen transformer and the 0.8657 floor. It drops one head in block 1, prunes 30% of the block-1 FFN, and recovers for 400 steps. The measured note is [docs/report/transformer-block1-head-block1-ffn.md](docs/report/transformer-block1-head-block1-ffn.md). Spec: [docs/specs/transformer-block1-head-block1-ffn.md](docs/specs/transformer-block1-head-block1-ffn.md). The 400-step transformer table is unchanged.

## Time the same-block rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.block1_head_block1_ffn_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the six same-block rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the same-block note. The measured note is [docs/report/transformer-block1-head-block1-ffn-runtime.md](docs/report/transformer-block1-head-block1-ffn-runtime.md). Spec: [docs/specs/transformer-block1-head-block1-ffn-runtime.md](docs/specs/transformer-block1-head-block1-ffn-runtime.md).

## Combine the block-0 head drop with the block-0 FFN prune

```bash
python -m nef.transformer.block0_head_block0_ffn --quality-floor 0.99 --publish docs/report
```

This keeps the frozen transformer and the 0.8657 floor. It drops one head in block 0, prunes 30% of the block-0 FFN, and recovers for 400 steps. The measured note is [docs/report/transformer-block0-head-block0-ffn.md](docs/report/transformer-block0-head-block0-ffn.md). Spec: [docs/specs/transformer-block0-head-block0-ffn.md](docs/specs/transformer-block0-head-block0-ffn.md). The 400-step transformer table is unchanged.

## Time the block-0 same-block rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.block0_head_block0_ffn_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the six block-0 same-block rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the block-0 same-block note. The measured note is [docs/report/transformer-block0-head-block0-ffn-runtime.md](docs/report/transformer-block0-head-block0-ffn-runtime.md). Spec: [docs/specs/transformer-block0-head-block0-ffn-runtime.md](docs/specs/transformer-block0-head-block0-ffn-runtime.md).

## Combine the block-1 head drop with the block-0 FFN prune

```bash
python -m nef.transformer.block1_head_block0_ffn --quality-floor 0.99 --publish docs/report
```

This keeps the frozen transformer and the 0.8657 floor. It drops one head in block 1, prunes 30% of the block-0 FFN, and recovers for 400 steps. The measured note is [docs/report/transformer-block1-head-block0-ffn.md](docs/report/transformer-block1-head-block0-ffn.md). Spec: [docs/specs/transformer-block1-head-block0-ffn.md](docs/specs/transformer-block1-head-block0-ffn.md). The 400-step transformer table is unchanged.

## Time the remaining mixed-site rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.block1_head_block0_ffn_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the six remaining mixed-site rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the remaining mixed-site note. The measured note is [docs/report/transformer-block1-head-block0-ffn-runtime.md](docs/report/transformer-block1-head-block0-ffn-runtime.md). Spec: [docs/specs/transformer-block1-head-block0-ffn-runtime.md](docs/specs/transformer-block1-head-block0-ffn-runtime.md).

## Recover the two combination misses for 800 steps

```bash
python -m nef.transformer.combination_longer_recovery --quality-floor 0.99 --publish docs/report
```

This keeps the frozen transformer and the 0.8657 floor. It recovers the block-0 same-block miss and the remaining mixed-site miss for 800 Adam steps, and it re-times the 400-step reference rows in the same process. The measured note is [docs/report/transformer-combination-longer-recovery.md](docs/report/transformer-combination-longer-recovery.md). Spec: [docs/specs/transformer-combination-longer-recovery.md](docs/specs/transformer-combination-longer-recovery.md). The 400-step combination tables are unchanged.

## Time the combination longer-recovery rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.combination_longer_recovery_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the six combination longer-recovery rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the combination longer-recovery note. The measured note is [docs/report/transformer-combination-longer-recovery-runtime.md](docs/report/transformer-combination-longer-recovery-runtime.md). Spec: [docs/specs/transformer-combination-longer-recovery-runtime.md](docs/specs/transformer-combination-longer-recovery-runtime.md).

## Time INT8 of the transformer floor choice

```bash
python -m nef.transformer.int8_choice --quality-floor 0.99 --publish docs/report
```

This recovers `ffn prune 30%` for 400 Adam steps, then times that float row plus dequant and scaled INT8 of the same recovered weights. The measured note is [docs/report/transformer-int8-choice.md](docs/report/transformer-int8-choice.md). Spec: [docs/specs/transformer-int8-choice.md](docs/specs/transformer-int8-choice.md). The published transformer table is unchanged.

## Time the INT8-of-choice rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.int8_choice_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the four INT8-of-choice rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the INT8-of-choice note. The measured note is [docs/report/transformer-int8-choice-runtime.md](docs/report/transformer-int8-choice-runtime.md). Spec: [docs/specs/transformer-int8-choice-runtime.md](docs/specs/transformer-int8-choice-runtime.md).

## Time low-rank of the transformer floor choice

```bash
python -m nef.transformer.lowrank_choice --quality-floor 0.99 --publish docs/report
```

This recovers `ffn prune 30%` for 400 Adam steps, then times that float row plus explicit FFN factors at 0.5 and 0.25 of the same recovered weights. The measured note is [docs/report/transformer-lowrank-choice.md](docs/report/transformer-lowrank-choice.md). Spec: [docs/specs/transformer-lowrank-choice.md](docs/specs/transformer-lowrank-choice.md). The published transformer table is unchanged.

## Time the low-rank-of-choice rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.lowrank_choice_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the four low-rank-of-choice rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the low-rank-of-choice note. The measured note is [docs/report/transformer-lowrank-choice-runtime.md](docs/report/transformer-lowrank-choice-runtime.md). Spec: [docs/specs/transformer-lowrank-choice-runtime.md](docs/specs/transformer-lowrank-choice-runtime.md).

## Time recovery after low-rank of the transformer floor choice

```bash
python -m nef.transformer.lowrank_choice_recovery --quality-floor 0.99 --publish docs/report
```

This recovers `ffn prune 30%` for 400 Adam steps, factors the recovered FFN maps at 0.5 and 0.25, then recovers those factored nets for another 400 steps. The measured note is [docs/report/transformer-lowrank-choice-recovery.md](docs/report/transformer-lowrank-choice-recovery.md). Spec: [docs/specs/transformer-lowrank-choice-recovery.md](docs/specs/transformer-lowrank-choice-recovery.md). The published transformer table is unchanged.

## Time the post-factor recovery rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.lowrank_choice_recovery_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the six post-factor recovery rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the post-factor recovery note. The measured note is [docs/report/transformer-lowrank-choice-recovery-runtime.md](docs/report/transformer-lowrank-choice-recovery-runtime.md). Spec: [docs/specs/transformer-lowrank-choice-recovery-runtime.md](docs/specs/transformer-lowrank-choice-recovery-runtime.md).

## Time longer recovery after low-rank of the transformer floor choice

```bash
python -m nef.transformer.lowrank_choice_longer_recovery --quality-floor 0.99 --publish docs/report
```

This keeps the first recovery at 400 steps, factors the recovered prune-30% nets, then recovers those factored nets for 800 Adam steps from the factored weights. The 400-step post-factor rows stay as gated references. The measured note is [docs/report/transformer-lowrank-choice-longer-recovery.md](docs/report/transformer-lowrank-choice-longer-recovery.md). Spec: [docs/specs/transformer-lowrank-choice-longer-recovery.md](docs/specs/transformer-lowrank-choice-longer-recovery.md). The published transformer table is unchanged.

## Time the longer post-factor recovery rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.lowrank_choice_longer_recovery_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the eight longer post-factor recovery rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the longer post-factor recovery note. The measured note is [docs/report/transformer-lowrank-choice-longer-recovery-runtime.md](docs/report/transformer-lowrank-choice-longer-recovery-runtime.md). Spec: [docs/specs/transformer-lowrank-choice-longer-recovery-runtime.md](docs/specs/transformer-lowrank-choice-longer-recovery-runtime.md).

## Time INT8 of the other recovered transformer combinations

```bash
python -m nef.transformer.int8_recovered_combinations --quality-floor 0.99 --publish docs/report
```

This rebuilds the five recovered head-and-FFN combinations whose published accuracy already clears the floor, then times dequant and scaled INT8 of each recovered net. The float rows are gated to their published accuracies. The measured note is [docs/report/transformer-int8-recovered-combinations.md](docs/report/transformer-int8-recovered-combinations.md). Spec: [docs/specs/transformer-int8-recovered-combinations.md](docs/specs/transformer-int8-recovered-combinations.md). The published transformer table is unchanged.

## Time INT8 of the recovered transformer combinations under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.int8_recovered_combinations_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the 17 INT8 recovered-combination rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the INT8 recovered-combination note. The measured note is [docs/report/transformer-int8-recovered-combinations-runtime.md](docs/report/transformer-int8-recovered-combinations-runtime.md). Spec: [docs/specs/transformer-int8-recovered-combinations-runtime.md](docs/specs/transformer-int8-recovered-combinations-runtime.md).

## Time INT8 of the recovered single-site transformer rows

```bash
python -m nef.transformer.int8_recovered_single_site --quality-floor 0.99 --publish docs/report
```

This rebuilds the recovered one-site rows and the two 800-step head recoveries whose published accuracy already clears the floor, then times dequant and scaled INT8 of each recovered net. The float rows are gated to their published accuracies. The measured note is [docs/report/transformer-int8-recovered-single-site.md](docs/report/transformer-int8-recovered-single-site.md). Spec: [docs/specs/transformer-int8-recovered-single-site.md](docs/specs/transformer-int8-recovered-single-site.md). The published transformer table is unchanged.

## Time INT8 of the recovered single-site transformer rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.int8_recovered_single_site_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the 29 INT8 recovered single-site rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the INT8 recovered single-site note. The measured note is [docs/report/transformer-int8-recovered-single-site-runtime.md](docs/report/transformer-int8-recovered-single-site-runtime.md). Spec: [docs/specs/transformer-int8-recovered-single-site-runtime.md](docs/specs/transformer-int8-recovered-single-site-runtime.md).

## Time INT8 of the factored transformer rows

```bash
python -m nef.transformer.int8_factored --quality-floor 0.99 --publish docs/report
```

This rebuilds the recovered factored nets whose published accuracy already clears the floor, then times dequant and scaled INT8 of each factored net. Each thin factor is quantized, and the dequant path keeps the four FFN maps. The float rows are gated to their published accuracies. The measured note is [docs/report/transformer-int8-factored.md](docs/report/transformer-int8-factored.md). Spec: [docs/specs/transformer-int8-factored.md](docs/specs/transformer-int8-factored.md). The published transformer table is unchanged.

## Time INT8 of the factored transformer rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.int8_factored_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the 14 INT8 factored rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the INT8 factored note. The measured note is [docs/report/transformer-int8-factored-runtime.md](docs/report/transformer-int8-factored-runtime.md). Spec: [docs/specs/transformer-int8-factored-runtime.md](docs/specs/transformer-int8-factored-runtime.md).

## Time the transformer choice candidates

```bash
pip install -e ".[parity]"
python -m nef.transformer.choice_synthesis --quality-floor 0.99 --publish docs/report
```

This rebuilds the published transformer choice and the later rows that already cleared the floor and already beat that choice on both kernels. Each row is timed under NumPy, then PyTorch. Accuracy must match within 1e-12, and the NumPy accuracies must match the published notes. The measured note is [docs/report/transformer-choice-synthesis.md](docs/report/transformer-choice-synthesis.md). Spec: [docs/specs/transformer-choice-synthesis.md](docs/specs/transformer-choice-synthesis.md). The published transformer table is unchanged.

## Repeat the timing of the transformer choice candidates

```bash
pip install -e ".[parity]"
python -m nef.transformer.choice_repeat --quality-floor 0.99 --publish docs/report
```

This rebuilds the seven synthesis rows once and times them over 14 rounds under NumPy and PyTorch. A Williams balanced order gives each row every position equally often and balances which row follows which. Differences are paired within a round and reported with a 95% bootstrap interval. The measured note is [docs/report/transformer-choice-repeat.md](docs/report/transformer-choice-repeat.md). Spec: [docs/specs/transformer-choice-repeat.md](docs/specs/transformer-choice-repeat.md). The synthesis note is unchanged.

## Time the transformer choice candidates on a CUDA device

```bash
pip install -e ".[parity,gpu]"
python -m nef.transformer.choice_synthesis_gpu --probe
python -m nef.transformer.choice_synthesis_gpu --quality-floor 0.99 --publish docs/report
```

This times the seven synthesis rows on CUDA device 0, including the named transformer choice `int8 of head prune 1 + ffn prune 30% + recover 800`. A measured run uses float32 forwards, CUDA events, peak allocated VRAM, and NVML utilization and energy when those samples exist. If `torch.cuda.is_available()` is false, the command writes a status note and exits 2 rather than inventing timings. The note is [docs/report/transformer-choice-synthesis-gpu.md](docs/report/transformer-choice-synthesis-gpu.md). Spec: [docs/specs/transformer-choice-synthesis-gpu.md](docs/specs/transformer-choice-synthesis-gpu.md). The published CPU tables are unchanged.

## Time the transformer grid on a CUDA device

```bash
pip install -e ".[parity,gpu]"
python -m nef.transformer.gpu --probe
python -m nef.transformer.gpu --quality-floor 0.99 --publish docs/report
```

`--probe` prints CUDA and NVML capability without scoring the grid. A measured run times float32 transformer forwards with CUDA events on a device-resident batch of 64, records peak allocated VRAM, and fills utilization and energy per inference only when NVML returns samples. If `torch.cuda.is_available()` is false, the command writes a status note and exits 2 rather than inventing timings. The note is [docs/report/transformer-gpu.md](docs/report/transformer-gpu.md). Spec: [docs/specs/transformer-gpu.md](docs/specs/transformer-gpu.md).

## Time the same grid on a CUDA device

```bash
pip install -e ".[parity,gpu]"
python -m nef.gpu --probe
python -m nef.gpu --quality-floor 0.99 --publish docs/report
```

`--probe` prints CUDA and NVML capability without scoring the grid. A measured run times float32 forwards with CUDA events on a device-resident batch of 64, records peak allocated VRAM, and fills utilization and energy per inference only when NVML returns samples. If `torch.cuda.is_available()` is false, the command writes a status note and exits 2 rather than inventing timings. The note is [docs/report/gpu-protocol.md](docs/report/gpu-protocol.md).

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
pip install -e ".[dev,plot]"
pytest
```

PyTorch, Matplotlib, and NVML bindings are optional extras (`parity`, `plot`, `gpu`). The frontier figure needs the `plot` extra. The GPU protocol needs `parity` and `gpu`, plus a CUDA device for a measured table. The neuron tests need NumPy and pytest only.
