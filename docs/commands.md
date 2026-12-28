# Command index

Every measurement command in this repository, in the order it was built. Each command that scores a checkpoint expects the frozen files from the training steps. Commands that publish a note write into `docs/report/`. The specifications those notes cite are under `docs/specs/`. The [project README](../README.md) covers the question, the current results, and how to set up.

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

This changes one layer at a time. Hidden 128 and hidden 64 are pruned at 10%, 20%, and 30%. All three layers are factored at half rank and quarter rank. Each conversion is also reported after the same 400 recovery steps. The classifier is not pruned. The command re-scores the checkpoint and stops if that accuracy is not 0.8827 within 0.0001. Labels are high, medium, or low from the floor. The measured note is [docs/report/layer-sensitivity.md](report/layer-sensitivity.md).

## Time the same grid under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.runtime --quality-floor 0.99 --publish docs/report
```

This reuses the version-1 conversion grid. For each configuration it scores and times NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12. Each runtime picks the fastest row above the floor. The measured note is [docs/report/pytorch-runtime.md](report/pytorch-runtime.md).

## Train the patch transformer

```bash
python -m nef.transformer.train
python -m nef.transformer.bench --quality-floor 0.99 --publish docs/report
```

This builds a tiny 2-block, 4-head patch transformer on the same Fashion-MNIST split, freezes `experiments/runs/fashion-mnist-transformer.npz`, then times FFN prune, explicit FFN low-rank factors, INT8 dequant, INT8 scaled, attention-head prune, head prune combined with FFN prune, and recovery under a floor of 99% of that transformer's own test accuracy. Specs: [docs/specs/transformer.md](specs/transformer.md), [docs/specs/transformer-ffn-factors.md](specs/transformer-ffn-factors.md), [docs/specs/transformer-int8-scaled.md](specs/transformer-int8-scaled.md), [docs/specs/transformer-head-prune.md](specs/transformer-head-prune.md), and [docs/specs/transformer-head-ffn-prune.md](specs/transformer-head-ffn-prune.md).

## Time the transformer grid under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.runtime --quality-floor 0.99 --publish docs/report
```

This reuses the published transformer conversion grid, including head prune combined with FFN prune. For each configuration it scores and times NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12. Each runtime picks the fastest row above 99% of this transformer's own baseline. The measured note is [docs/report/transformer-pytorch-runtime.md](report/transformer-pytorch-runtime.md). Spec: [docs/specs/transformer-pytorch-combined-grid.md](specs/transformer-pytorch-combined-grid.md).

## Recover two transformer near misses for 800 steps

```bash
python -m nef.transformer.longer_recovery --quality-floor 0.99 --publish docs/report
```

This keeps the frozen transformer and the 0.8657 floor. It re-times `ffn prune 30% + recover` at 400 steps, then recovers `head prune 1` and `head prune 1 + ffn prune 30%` for 800 steps. The measured note is [docs/report/transformer-longer-recovery.md](report/transformer-longer-recovery.md). Spec: [docs/specs/transformer-longer-recovery.md](specs/transformer-longer-recovery.md). The 400-step transformer table is unchanged.

## Time the 800-step rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.longer_recovery_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the six longer-recovery rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the longer-recovery note. The measured note is [docs/report/transformer-longer-recovery-runtime.md](report/transformer-longer-recovery-runtime.md). Spec: [docs/specs/transformer-longer-recovery-runtime.md](specs/transformer-longer-recovery-runtime.md).

## Shrink one transformer site at a time

```bash
python -m nef.transformer.sensitivity --quality-floor 0.99 --publish docs/report
```

This changes one FFN block, or the heads of one block, and leaves the other block as it was in the frozen checkpoint. Each pair is labeled high, medium, or low against the 0.8657 floor. The measured note is [docs/report/transformer-sensitivity.md](report/transformer-sensitivity.md). Spec: [docs/specs/transformer-sensitivity.md](specs/transformer-sensitivity.md). The published transformer choice is unchanged.

## Time the sensitivity rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.sensitivity_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the 17 one-site rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the sensitivity note. The measured note is [docs/report/transformer-sensitivity-runtime.md](report/transformer-sensitivity-runtime.md). Spec: [docs/specs/transformer-sensitivity-runtime.md](specs/transformer-sensitivity-runtime.md).

## Recover the block-0 head miss for 800 steps

```bash
python -m nef.transformer.block0_head_recovery --quality-floor 0.99 --publish docs/report
```

This keeps the frozen transformer and the 0.8657 floor. It re-times `ffn prune 30% + recover` at 400 steps, then recovers `block 0 head prune 1` for 400 and 800 steps. The measured note is [docs/report/transformer-block0-head-recovery.md](report/transformer-block0-head-recovery.md). Spec: [docs/specs/transformer-block0-head-recovery.md](specs/transformer-block0-head-recovery.md). The 400-step transformer table is unchanged.

## Time the block-0 recovery rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.block0_head_recovery_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the four block-0 head recovery rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the block-0 head recovery note. The measured note is [docs/report/transformer-block0-head-recovery-runtime.md](report/transformer-block0-head-recovery-runtime.md). Spec: [docs/specs/transformer-block0-head-recovery-runtime.md](specs/transformer-block0-head-recovery-runtime.md).

## Combine the block-0 head drop with the block-1 FFN prune

```bash
python -m nef.transformer.block0_head_block1_ffn --quality-floor 0.99 --publish docs/report
```

This keeps the frozen transformer and the 0.8657 floor. It drops one head in block 0, prunes 30% of the block-1 FFN, and recovers for 400 steps. The measured note is [docs/report/transformer-block0-head-block1-ffn.md](report/transformer-block0-head-block1-ffn.md). Spec: [docs/specs/transformer-block0-head-block1-ffn.md](specs/transformer-block0-head-block1-ffn.md). The 400-step transformer table is unchanged.

## Time the mixed-site rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.block0_head_block1_ffn_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the six mixed-site rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the mixed-site note. The measured note is [docs/report/transformer-block0-head-block1-ffn-runtime.md](report/transformer-block0-head-block1-ffn-runtime.md). Spec: [docs/specs/transformer-block0-head-block1-ffn-runtime.md](specs/transformer-block0-head-block1-ffn-runtime.md).

## Combine the block-1 head drop with the block-1 FFN prune

```bash
python -m nef.transformer.block1_head_block1_ffn --quality-floor 0.99 --publish docs/report
```

This keeps the frozen transformer and the 0.8657 floor. It drops one head in block 1, prunes 30% of the block-1 FFN, and recovers for 400 steps. The measured note is [docs/report/transformer-block1-head-block1-ffn.md](report/transformer-block1-head-block1-ffn.md). Spec: [docs/specs/transformer-block1-head-block1-ffn.md](specs/transformer-block1-head-block1-ffn.md). The 400-step transformer table is unchanged.

## Time the same-block rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.block1_head_block1_ffn_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the six same-block rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the same-block note. The measured note is [docs/report/transformer-block1-head-block1-ffn-runtime.md](report/transformer-block1-head-block1-ffn-runtime.md). Spec: [docs/specs/transformer-block1-head-block1-ffn-runtime.md](specs/transformer-block1-head-block1-ffn-runtime.md).

## Combine the block-0 head drop with the block-0 FFN prune

```bash
python -m nef.transformer.block0_head_block0_ffn --quality-floor 0.99 --publish docs/report
```

This keeps the frozen transformer and the 0.8657 floor. It drops one head in block 0, prunes 30% of the block-0 FFN, and recovers for 400 steps. The measured note is [docs/report/transformer-block0-head-block0-ffn.md](report/transformer-block0-head-block0-ffn.md). Spec: [docs/specs/transformer-block0-head-block0-ffn.md](specs/transformer-block0-head-block0-ffn.md). The 400-step transformer table is unchanged.

## Time the block-0 same-block rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.block0_head_block0_ffn_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the six block-0 same-block rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the block-0 same-block note. The measured note is [docs/report/transformer-block0-head-block0-ffn-runtime.md](report/transformer-block0-head-block0-ffn-runtime.md). Spec: [docs/specs/transformer-block0-head-block0-ffn-runtime.md](specs/transformer-block0-head-block0-ffn-runtime.md).

## Combine the block-1 head drop with the block-0 FFN prune

```bash
python -m nef.transformer.block1_head_block0_ffn --quality-floor 0.99 --publish docs/report
```

This keeps the frozen transformer and the 0.8657 floor. It drops one head in block 1, prunes 30% of the block-0 FFN, and recovers for 400 steps. The measured note is [docs/report/transformer-block1-head-block0-ffn.md](report/transformer-block1-head-block0-ffn.md). Spec: [docs/specs/transformer-block1-head-block0-ffn.md](specs/transformer-block1-head-block0-ffn.md). The 400-step transformer table is unchanged.

## Time the remaining mixed-site rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.block1_head_block0_ffn_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the six remaining mixed-site rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the remaining mixed-site note. The measured note is [docs/report/transformer-block1-head-block0-ffn-runtime.md](report/transformer-block1-head-block0-ffn-runtime.md). Spec: [docs/specs/transformer-block1-head-block0-ffn-runtime.md](specs/transformer-block1-head-block0-ffn-runtime.md).

## Recover the two combination misses for 800 steps

```bash
python -m nef.transformer.combination_longer_recovery --quality-floor 0.99 --publish docs/report
```

This keeps the frozen transformer and the 0.8657 floor. It recovers the block-0 same-block miss and the remaining mixed-site miss for 800 Adam steps, and it re-times the 400-step reference rows in the same process. The measured note is [docs/report/transformer-combination-longer-recovery.md](report/transformer-combination-longer-recovery.md). Spec: [docs/specs/transformer-combination-longer-recovery.md](specs/transformer-combination-longer-recovery.md). The 400-step combination tables are unchanged.

## Time the combination longer-recovery rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.combination_longer_recovery_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the six combination longer-recovery rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the combination longer-recovery note. The measured note is [docs/report/transformer-combination-longer-recovery-runtime.md](report/transformer-combination-longer-recovery-runtime.md). Spec: [docs/specs/transformer-combination-longer-recovery-runtime.md](specs/transformer-combination-longer-recovery-runtime.md).

## Time INT8 of the transformer floor choice

```bash
python -m nef.transformer.int8_choice --quality-floor 0.99 --publish docs/report
```

This recovers `ffn prune 30%` for 400 Adam steps, then times that float row plus dequant and scaled INT8 of the same recovered weights. The measured note is [docs/report/transformer-int8-choice.md](report/transformer-int8-choice.md). Spec: [docs/specs/transformer-int8-choice.md](specs/transformer-int8-choice.md). The published transformer table is unchanged.

## Time the INT8-of-choice rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.int8_choice_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the four INT8-of-choice rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the INT8-of-choice note. The measured note is [docs/report/transformer-int8-choice-runtime.md](report/transformer-int8-choice-runtime.md). Spec: [docs/specs/transformer-int8-choice-runtime.md](specs/transformer-int8-choice-runtime.md).

## Time low-rank of the transformer floor choice

```bash
python -m nef.transformer.lowrank_choice --quality-floor 0.99 --publish docs/report
```

This recovers `ffn prune 30%` for 400 Adam steps, then times that float row plus explicit FFN factors at 0.5 and 0.25 of the same recovered weights. The measured note is [docs/report/transformer-lowrank-choice.md](report/transformer-lowrank-choice.md). Spec: [docs/specs/transformer-lowrank-choice.md](specs/transformer-lowrank-choice.md). The published transformer table is unchanged.

## Time the low-rank-of-choice rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.lowrank_choice_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the four low-rank-of-choice rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the low-rank-of-choice note. The measured note is [docs/report/transformer-lowrank-choice-runtime.md](report/transformer-lowrank-choice-runtime.md). Spec: [docs/specs/transformer-lowrank-choice-runtime.md](specs/transformer-lowrank-choice-runtime.md).

## Time recovery after low-rank of the transformer floor choice

```bash
python -m nef.transformer.lowrank_choice_recovery --quality-floor 0.99 --publish docs/report
```

This recovers `ffn prune 30%` for 400 Adam steps, factors the recovered FFN maps at 0.5 and 0.25, then recovers those factored nets for another 400 steps. The measured note is [docs/report/transformer-lowrank-choice-recovery.md](report/transformer-lowrank-choice-recovery.md). Spec: [docs/specs/transformer-lowrank-choice-recovery.md](specs/transformer-lowrank-choice-recovery.md). The published transformer table is unchanged.

## Time the post-factor recovery rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.lowrank_choice_recovery_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the six post-factor recovery rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the post-factor recovery note. The measured note is [docs/report/transformer-lowrank-choice-recovery-runtime.md](report/transformer-lowrank-choice-recovery-runtime.md). Spec: [docs/specs/transformer-lowrank-choice-recovery-runtime.md](specs/transformer-lowrank-choice-recovery-runtime.md).

## Time longer recovery after low-rank of the transformer floor choice

```bash
python -m nef.transformer.lowrank_choice_longer_recovery --quality-floor 0.99 --publish docs/report
```

This keeps the first recovery at 400 steps, factors the recovered prune-30% nets, then recovers those factored nets for 800 Adam steps from the factored weights. The 400-step post-factor rows stay as gated references. The measured note is [docs/report/transformer-lowrank-choice-longer-recovery.md](report/transformer-lowrank-choice-longer-recovery.md). Spec: [docs/specs/transformer-lowrank-choice-longer-recovery.md](specs/transformer-lowrank-choice-longer-recovery.md). The published transformer table is unchanged.

## Time the longer post-factor recovery rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.lowrank_choice_longer_recovery_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the eight longer post-factor recovery rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the longer post-factor recovery note. The measured note is [docs/report/transformer-lowrank-choice-longer-recovery-runtime.md](report/transformer-lowrank-choice-longer-recovery-runtime.md). Spec: [docs/specs/transformer-lowrank-choice-longer-recovery-runtime.md](specs/transformer-lowrank-choice-longer-recovery-runtime.md).

## Time INT8 of the other recovered transformer combinations

```bash
python -m nef.transformer.int8_recovered_combinations --quality-floor 0.99 --publish docs/report
```

This rebuilds the five recovered head-and-FFN combinations whose published accuracy already clears the floor, then times dequant and scaled INT8 of each recovered net. The float rows are gated to their published accuracies. The measured note is [docs/report/transformer-int8-recovered-combinations.md](report/transformer-int8-recovered-combinations.md). Spec: [docs/specs/transformer-int8-recovered-combinations.md](specs/transformer-int8-recovered-combinations.md). The published transformer table is unchanged.

## Time INT8 of the recovered transformer combinations under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.int8_recovered_combinations_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the 17 INT8 recovered-combination rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the INT8 recovered-combination note. The measured note is [docs/report/transformer-int8-recovered-combinations-runtime.md](report/transformer-int8-recovered-combinations-runtime.md). Spec: [docs/specs/transformer-int8-recovered-combinations-runtime.md](specs/transformer-int8-recovered-combinations-runtime.md).

## Time INT8 of the recovered single-site transformer rows

```bash
python -m nef.transformer.int8_recovered_single_site --quality-floor 0.99 --publish docs/report
```

This rebuilds the recovered one-site rows and the two 800-step head recoveries whose published accuracy already clears the floor, then times dequant and scaled INT8 of each recovered net. The float rows are gated to their published accuracies. The measured note is [docs/report/transformer-int8-recovered-single-site.md](report/transformer-int8-recovered-single-site.md). Spec: [docs/specs/transformer-int8-recovered-single-site.md](specs/transformer-int8-recovered-single-site.md). The published transformer table is unchanged.

## Time INT8 of the recovered single-site transformer rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.int8_recovered_single_site_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the 29 INT8 recovered single-site rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the INT8 recovered single-site note. The measured note is [docs/report/transformer-int8-recovered-single-site-runtime.md](report/transformer-int8-recovered-single-site-runtime.md). Spec: [docs/specs/transformer-int8-recovered-single-site-runtime.md](specs/transformer-int8-recovered-single-site-runtime.md).

## Time INT8 of the factored transformer rows

```bash
python -m nef.transformer.int8_factored --quality-floor 0.99 --publish docs/report
```

This rebuilds the recovered factored nets whose published accuracy already clears the floor, then times dequant and scaled INT8 of each factored net. Each thin factor is quantized, and the dequant path keeps the four FFN maps. The float rows are gated to their published accuracies. The measured note is [docs/report/transformer-int8-factored.md](report/transformer-int8-factored.md). Spec: [docs/specs/transformer-int8-factored.md](specs/transformer-int8-factored.md). The published transformer table is unchanged.

## Time INT8 of the factored transformer rows under PyTorch

```bash
pip install -e ".[parity]"
python -m nef.transformer.int8_factored_runtime --quality-floor 0.99 --publish docs/report
```

This rebuilds the 14 INT8 factored rows and times each one under NumPy, then PyTorch, on CPU, float64, one thread. Accuracy must match within 1e-12, and the NumPy accuracies must match the INT8 factored note. The measured note is [docs/report/transformer-int8-factored-runtime.md](report/transformer-int8-factored-runtime.md). Spec: [docs/specs/transformer-int8-factored-runtime.md](specs/transformer-int8-factored-runtime.md).

## Time the transformer choice candidates

```bash
pip install -e ".[parity]"
python -m nef.transformer.choice_synthesis --quality-floor 0.99 --publish docs/report
```

This rebuilds the published transformer choice and the later rows that already cleared the floor and already beat that choice on both kernels. Each row is timed under NumPy, then PyTorch. Accuracy must match within 1e-12, and the NumPy accuracies must match the published notes. The measured note is [docs/report/transformer-choice-synthesis.md](report/transformer-choice-synthesis.md). Spec: [docs/specs/transformer-choice-synthesis.md](specs/transformer-choice-synthesis.md). The published transformer table is unchanged.

## Repeat the timing of the transformer choice candidates

```bash
pip install -e ".[parity]"
python -m nef.transformer.choice_repeat --quality-floor 0.99 --publish docs/report
```

This rebuilds the seven synthesis rows once and times them over 14 rounds under NumPy and PyTorch. A Williams balanced order gives each row every position equally often and balances which row follows which. Differences are paired within a round and reported with a 95% bootstrap interval. The measured note is [docs/report/transformer-choice-repeat.md](report/transformer-choice-repeat.md). Spec: [docs/specs/transformer-choice-repeat.md](specs/transformer-choice-repeat.md). The synthesis note is unchanged.

## Time the transformer choice candidates on a CUDA device

```bash
pip install -e ".[parity,gpu]"
python -m nef.transformer.choice_synthesis_gpu --probe
python -m nef.transformer.choice_synthesis_gpu --quality-floor 0.99 --publish docs/report
```

This times the seven synthesis rows on CUDA device 0, including the named transformer choice `int8 of head prune 1 + ffn prune 30% + recover 800`. A measured run uses float32 forwards, CUDA events, peak allocated VRAM, and NVML utilization and energy when those samples exist. If `torch.cuda.is_available()` is false, the command writes a status note and exits 2 rather than inventing timings. The note is [docs/report/transformer-choice-synthesis-gpu.md](report/transformer-choice-synthesis-gpu.md). Spec: [docs/specs/transformer-choice-synthesis-gpu.md](specs/transformer-choice-synthesis-gpu.md). The published CPU tables are unchanged.

## Time the transformer grid on a CUDA device

```bash
pip install -e ".[parity,gpu]"
python -m nef.transformer.gpu --probe
python -m nef.transformer.gpu --quality-floor 0.99 --publish docs/report
```

`--probe` prints CUDA and NVML capability without scoring the grid. A measured run times float32 transformer forwards with CUDA events on a device-resident batch of 64, records peak allocated VRAM, and fills utilization and energy per inference only when NVML returns samples. If `torch.cuda.is_available()` is false, the command writes a status note and exits 2 rather than inventing timings. The note is [docs/report/transformer-gpu.md](report/transformer-gpu.md). Spec: [docs/specs/transformer-gpu.md](specs/transformer-gpu.md).

## Time the same grid on a CUDA device

```bash
pip install -e ".[parity,gpu]"
python -m nef.gpu --probe
python -m nef.gpu --quality-floor 0.99 --publish docs/report
```

`--probe` prints CUDA and NVML capability without scoring the grid. A measured run times float32 forwards with CUDA events on a device-resident batch of 64, records peak allocated VRAM, and fills utilization and energy per inference only when NVML returns samples. If `torch.cuda.is_available()` is false, the command writes a status note and exits 2 rather than inventing timings. The note is [docs/report/gpu-protocol.md](report/gpu-protocol.md).

## Check the baseline against PyTorch

```bash
pip install -e ".[parity]"
python -m nef.parity
```

This loads the frozen checkpoint, compares gradients on the first 128 test images, and trains the float64 PyTorch copy for the same 12 epochs. PyTorch is not imported by the NumPy trainer.

