# Reports

The current answers are in the [project README](../../README.md). The MLP choice is [Version 1](v1-fashion-mnist.md). The transformer result is the [repeat timing](transformer-choice-repeat.md), read beside the earlier [synthesis](transformer-choice-synthesis.md). The notes below are the record of each run, in the order they were measured.

[Version 1](v1-fashion-mnist.md) is the measurement of the frozen Fashion-MNIST baseline and its conversions. The figure is [frontier.png](frontier.png). Both were written by `python -m nef.bench --publish docs/report`.

A fresh run also writes `experiments/runs/frontier/`, which is gitignored. The committed note is the run that produced these two files.

[Layer sensitivity](layer-sensitivity.md) is the one-layer measurement. It does not replace the version-1 note. Its specification is [docs/specs/layer-sensitivity.md](../specs/layer-sensitivity.md).

[PyTorch runtime](pytorch-runtime.md) times the version-1 grid under NumPy and PyTorch in one process. Its specification is [docs/specs/pytorch-runtime.md](../specs/pytorch-runtime.md).

[GPU protocol](gpu-protocol.md) times the same grid on a CUDA device when one is present, with VRAM, utilization, and energy when NVML returns samples. On a host without CUDA it is a status note, not a timing table. Its specification is [docs/specs/gpu-protocol.md](../specs/gpu-protocol.md).

[Transformer](transformer.md) times the Fashion-MNIST patch transformer conversion grid. Architecture: [docs/specs/transformer.md](../specs/transformer.md). Explicit FFN factors: [docs/specs/transformer-ffn-factors.md](../specs/transformer-ffn-factors.md). Scaled INT8: [docs/specs/transformer-int8-scaled.md](../specs/transformer-int8-scaled.md). Head prune: [docs/specs/transformer-head-prune.md](../specs/transformer-head-prune.md). Head prune plus FFN prune: [docs/specs/transformer-head-ffn-prune.md](../specs/transformer-head-ffn-prune.md).

[Transformer PyTorch runtime](transformer-pytorch-runtime.md) times the current transformer grid under NumPy and PyTorch in one process, including the head-prune plus FFN-prune combination rows. Its specification is [docs/specs/transformer-pytorch-combined-grid.md](../specs/transformer-pytorch-combined-grid.md).

[Transformer longer recovery](transformer-longer-recovery.md) recovers the two 0.8626 near misses for 800 Adam steps. It does not replace the 400-step transformer table. Its specification is [docs/specs/transformer-longer-recovery.md](../specs/transformer-longer-recovery.md).

[Transformer longer-recovery PyTorch runtime](transformer-longer-recovery-runtime.md) times those six rows under NumPy and PyTorch in one process. Its specification is [docs/specs/transformer-longer-recovery-runtime.md](../specs/transformer-longer-recovery-runtime.md).

[Transformer sensitivity](transformer-sensitivity.md) shrinks one FFN block or the heads of one block at a time. It does not replace the transformer frontier. Its specification is [docs/specs/transformer-sensitivity.md](../specs/transformer-sensitivity.md).

[Transformer sensitivity PyTorch runtime](transformer-sensitivity-runtime.md) times those 17 rows under NumPy and PyTorch in one process. Its specification is [docs/specs/transformer-sensitivity-runtime.md](../specs/transformer-sensitivity-runtime.md).

[Transformer block-0 head recovery](transformer-block0-head-recovery.md) recovers the block-0 head-prune near miss for 800 Adam steps. It does not replace the 400-step transformer table. Its specification is [docs/specs/transformer-block0-head-recovery.md](../specs/transformer-block0-head-recovery.md).

[Transformer block-0 head recovery PyTorch runtime](transformer-block0-head-recovery-runtime.md) times those four rows under NumPy and PyTorch in one process. Its specification is [docs/specs/transformer-block0-head-recovery-runtime.md](../specs/transformer-block0-head-recovery-runtime.md).

[Transformer block-0 head plus block-1 FFN prune](transformer-block0-head-block1-ffn.md) combines the block-0 head drop with a 30% prune of the block-1 FFN. It does not replace the 400-step transformer table. Its specification is [docs/specs/transformer-block0-head-block1-ffn.md](../specs/transformer-block0-head-block1-ffn.md).

[Transformer block-0 head plus block-1 FFN prune PyTorch runtime](transformer-block0-head-block1-ffn-runtime.md) times those six rows under NumPy and PyTorch in one process. Its specification is [docs/specs/transformer-block0-head-block1-ffn-runtime.md](../specs/transformer-block0-head-block1-ffn-runtime.md).

[Transformer block-1 head plus block-1 FFN prune](transformer-block1-head-block1-ffn.md) combines the block-1 head drop with a 30% prune of the block-1 FFN. It does not replace the 400-step transformer table. Its specification is [docs/specs/transformer-block1-head-block1-ffn.md](../specs/transformer-block1-head-block1-ffn.md).

[Transformer block-1 head plus block-1 FFN prune PyTorch runtime](transformer-block1-head-block1-ffn-runtime.md) times those six rows under NumPy and PyTorch in one process. Its specification is [docs/specs/transformer-block1-head-block1-ffn-runtime.md](../specs/transformer-block1-head-block1-ffn-runtime.md).

[Transformer block-0 head plus block-0 FFN prune](transformer-block0-head-block0-ffn.md) combines the block-0 head drop with a 30% prune of the block-0 FFN. It does not replace the 400-step transformer table. Its specification is [docs/specs/transformer-block0-head-block0-ffn.md](../specs/transformer-block0-head-block0-ffn.md).

[Transformer block-0 head plus block-0 FFN prune PyTorch runtime](transformer-block0-head-block0-ffn-runtime.md) times those six rows under NumPy and PyTorch in one process. Its specification is [docs/specs/transformer-block0-head-block0-ffn-runtime.md](../specs/transformer-block0-head-block0-ffn-runtime.md).

[Transformer block-1 head plus block-0 FFN prune](transformer-block1-head-block0-ffn.md) combines the block-1 head drop with a 30% prune of the block-0 FFN. It does not replace the 400-step transformer table. Its specification is [docs/specs/transformer-block1-head-block0-ffn.md](../specs/transformer-block1-head-block0-ffn.md).

[Transformer block-1 head plus block-0 FFN prune PyTorch runtime](transformer-block1-head-block0-ffn-runtime.md) times those six rows under NumPy and PyTorch in one process. Its specification is [docs/specs/transformer-block1-head-block0-ffn-runtime.md](../specs/transformer-block1-head-block0-ffn-runtime.md).

[Transformer combination longer recovery](transformer-combination-longer-recovery.md) recovers the two combination misses for 800 Adam steps. It does not replace the 400-step combination tables. Its specification is [docs/specs/transformer-combination-longer-recovery.md](../specs/transformer-combination-longer-recovery.md).

[Transformer combination longer recovery PyTorch runtime](transformer-combination-longer-recovery-runtime.md) times those six rows under NumPy and PyTorch in one process. Its specification is [docs/specs/transformer-combination-longer-recovery-runtime.md](../specs/transformer-combination-longer-recovery-runtime.md).

[Transformer GPU protocol](transformer-gpu.md) times the published transformer grid on a CUDA device when one is present, with VRAM, utilization, and energy when NVML returns samples. On a host without CUDA it is a status note, not a timing table. Its specification is [docs/specs/transformer-gpu.md](../specs/transformer-gpu.md).

[Transformer INT8 of the floor choice](transformer-int8-choice.md) quantizes `ffn prune 30% + recover` with dequant and scaled INT8. It does not replace the published transformer table. Its specification is [docs/specs/transformer-int8-choice.md](../specs/transformer-int8-choice.md).

[Transformer INT8 of the floor choice PyTorch runtime](transformer-int8-choice-runtime.md) times those four rows under NumPy and PyTorch in one process. Its specification is [docs/specs/transformer-int8-choice-runtime.md](../specs/transformer-int8-choice-runtime.md).

[Transformer low-rank of the floor choice](transformer-lowrank-choice.md) applies explicit FFN factors at 0.5 and 0.25 to `ffn prune 30% + recover`. It does not replace the published transformer table. Its specification is [docs/specs/transformer-lowrank-choice.md](../specs/transformer-lowrank-choice.md).

[Transformer low-rank of the floor choice PyTorch runtime](transformer-lowrank-choice-runtime.md) times those four rows under NumPy and PyTorch in one process. Its specification is [docs/specs/transformer-lowrank-choice-runtime.md](../specs/transformer-lowrank-choice-runtime.md).

[Transformer recovery after low-rank of the floor choice](transformer-lowrank-choice-recovery.md) recovers the factored prune-30% nets for another 400 Adam steps. It does not replace the published transformer table or the unrecovered low-rank-of-choice notes. Its specification is [docs/specs/transformer-lowrank-choice-recovery.md](../specs/transformer-lowrank-choice-recovery.md).

[Transformer recovery after low-rank of the floor choice PyTorch runtime](transformer-lowrank-choice-recovery-runtime.md) times those six rows under NumPy and PyTorch in one process. Its specification is [docs/specs/transformer-lowrank-choice-recovery-runtime.md](../specs/transformer-lowrank-choice-recovery-runtime.md).

[Transformer longer recovery after low-rank of the floor choice](transformer-lowrank-choice-longer-recovery.md) recovers the factored prune-30% nets for 800 Adam steps. It does not replace the 400-step post-factor recovery notes or the published transformer table. Its specification is [docs/specs/transformer-lowrank-choice-longer-recovery.md](../specs/transformer-lowrank-choice-longer-recovery.md).

[Transformer longer recovery after low-rank of the floor choice PyTorch runtime](transformer-lowrank-choice-longer-recovery-runtime.md) times those eight rows under NumPy and PyTorch in one process. Its specification is [docs/specs/transformer-lowrank-choice-longer-recovery-runtime.md](../specs/transformer-lowrank-choice-longer-recovery-runtime.md).

[Transformer INT8 of recovered head and FFN combinations](transformer-int8-recovered-combinations.md) quantizes the recovered head-and-FFN combinations that already clear the floor. It does not replace the published transformer table or the INT8-of-choice notes. Its specification is [docs/specs/transformer-int8-recovered-combinations.md](../specs/transformer-int8-recovered-combinations.md).

[Transformer INT8 of recovered head and FFN combinations PyTorch runtime](transformer-int8-recovered-combinations-runtime.md) times those 17 rows under NumPy and PyTorch in one process. Its specification is [docs/specs/transformer-int8-recovered-combinations-runtime.md](../specs/transformer-int8-recovered-combinations-runtime.md).

[Transformer INT8 of recovered single-site rows](transformer-int8-recovered-single-site.md) quantizes the recovered one-site rows and the two 800-step head recoveries that already clear the floor. It does not replace the published transformer table or the earlier INT8 notes. Its specification is [docs/specs/transformer-int8-recovered-single-site.md](../specs/transformer-int8-recovered-single-site.md).

[Transformer INT8 of recovered single-site rows PyTorch runtime](transformer-int8-recovered-single-site-runtime.md) times those 29 rows under NumPy and PyTorch in one process. Its specification is [docs/specs/transformer-int8-recovered-single-site-runtime.md](../specs/transformer-int8-recovered-single-site-runtime.md).

[Transformer INT8 of factored rows](transformer-int8-factored.md) quantizes the recovered factored nets that already clear the floor. It does not replace the published transformer table or the earlier INT8 notes. Its specification is [docs/specs/transformer-int8-factored.md](../specs/transformer-int8-factored.md).

[Transformer INT8 of factored rows PyTorch runtime](transformer-int8-factored-runtime.md) times those 14 rows under NumPy and PyTorch in one process. Its specification is [docs/specs/transformer-int8-factored-runtime.md](../specs/transformer-int8-factored-runtime.md).

[Transformer choice synthesis](transformer-choice-synthesis.md) times the published transformer choice and the later rows that already beat it on both kernels, in one process. Both runtimes choose `int8 of head prune 1 + ffn prune 30% + recover 800`. Its specification is [docs/specs/transformer-choice-synthesis.md](../specs/transformer-choice-synthesis.md). The published transformer table is unchanged.

[Transformer choice repeat timing](transformer-choice-repeat.md) times those seven rows over 14 rounds in a balanced order. The combined head-and-FFN prune stays ahead of the other candidates, and its INT8 and float versions differ by less than 0.1%. Its specification is [docs/specs/transformer-choice-repeat.md](../specs/transformer-choice-repeat.md).

[Transformer choice synthesis on a CUDA device](transformer-choice-synthesis-gpu.md) times those seven rows on a CUDA device when one is present. On a host without CUDA it is a status note, not a timing table. Its specification is [docs/specs/transformer-choice-synthesis-gpu.md](../specs/transformer-choice-synthesis-gpu.md).
