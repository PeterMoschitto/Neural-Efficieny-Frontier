# Neural Efficiency Frontier

**[Open the live dashboard](https://petermoschitto.github.io/Neural-Efficieny-Frontier/)**

This lab trains two small Fashion-MNIST networks from scratch, freezes them, converts copies of each one, and times the copies. A conversion is eligible only when it keeps at least 99% of that network's own test accuracy. Among the eligible conversions, the choice is the fastest one that was actually measured. A smaller matrix is not treated as a faster program.

## Results

All CPU timings below use one thread, one batch of 64 test images, and float64. Accuracy and speed are separate columns because a faster conversion can still lose accuracy.

### MLP

The network is a multilayer perceptron, 784 to 128 to 64 to 10. The frozen seed-0 checkpoint scores 0.8827, so the floor is 0.8739.

| | Baseline | Choice: `prune 30% + recover` |
| --- | ---: | ---: |
| Test accuracy | 0.8827 | 0.8819 |
| FLOPs per image | 218368 | 150120 |
| Stored bytes | 875088 | 601640 |
| NumPy throughput | 260309.4/s | 342569.4/s |

The choice prunes 30% of each hidden layer and then takes 400 Adam steps. On the same grid, PyTorch also picks `prune 30% + recover`. The table is [docs/report/v1-fashion-mnist.md](docs/report/v1-fashion-mnist.md). The PyTorch check is [docs/report/pytorch-runtime.md](docs/report/pytorch-runtime.md).

![MLP accuracy against throughput](docs/report/frontier.png)

### Transformer

The network is a tiny 2-block, 4-head patch transformer. The frozen checkpoint scores 0.8744, so the floor is 0.8657.

The first transformer table chose `ffn prune 30% + recover`. Later measurements found faster conversions that still clear the floor. A single timing of those candidates named `int8 of head prune 1 + ffn prune 30% + recover 800`. A repeat timing then measured the same seven rows over 14 rounds, with the order balanced so no row always ran in the same position.

| Runtime | Fastest by median | Lead over `ffn prune 30% + recover` | INT8 against the same float row |
| --- | --- | ---: | ---: |
| NumPy | INT8 version of the combined prune | 2.12% | +0.06% |
| PyTorch | Float combined prune | 15.16% | -0.07% |

The combined prune, in either its float or INT8 form, was the fastest row in all 14 rounds on both runtimes. The INT8 and float versions run the same shapes, because the INT8 weights are expanded back to float before timing, and their speeds differ by less than 0.1%. The repeat run therefore does not confirm a single transformer choice. `head prune 1 + ffn prune 30% + recover 800` is the only row in both top groups. The repeat note is [docs/report/transformer-choice-repeat.md](docs/report/transformer-choice-repeat.md). The earlier single-run note is unchanged at [docs/report/transformer-choice-synthesis.md](docs/report/transformer-choice-synthesis.md).

### What the measurements also showed

- **Speed does not follow FLOPs.** INT8 stores the MLP weights in about one eighth of the bytes and keeps the same FLOP count. On one CPU thread it was slower than the float baseline when the scale was applied after the product, and within 5% of the baseline when the weights were expanded back to float first.
- **The two CPU kernels can disagree.** Several transformer conversions looked faster in NumPy and did not stay faster under PyTorch. Each dual-kernel note records both timings.
- **Recovery changes the answer.** Low-rank factorization of the MLP cuts more FLOPs and misses the floor even after 400 recovery steps. On the transformer, a 30% FFN prune misses the floor before recovery and clears it after 400 steps.
- **GPU numbers are not measured yet.** The CUDA protocols are implemented. The machine that built this repository has no CUDA device, so the published GPU notes are status notes with no invented timings.
- **Each model was trained once.** The transformer row clears its floor by about 21 of the 10,000 test images, and the MLP choice clears its floor by about 80. Another training seed could change which conversions qualify.

## How a measurement works

Three kinds of result stay labeled separately.

- **Theoretical efficiency** is parameter count, stored bytes, and the FLOPs of the matrix multiplies.
- **Practical efficiency** is measured latency and throughput on a stated runtime.
- **Model quality** is test accuracy, and agreement with the frozen baseline's predictions.

The conversions are INT8 weights, structured pruning, and low-rank factorization, with a short Adam recovery on some rows. The test set is scored after the configuration is frozen. Latency discards 20 warmup iterations and keeps 100. The choice is the highest throughput among rows at or above the floor, and the floor is not lowered when nothing qualifies.

The plan is [docs/plan.md](docs/plan.md). Specifications are pinned in [docs/specs](docs/specs) before a run. Measured notes are in [docs/report](docs/report/README.md). Derivations are in [docs/learning](docs/learning/README.md).

## Run it

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,plot,parity]"
pytest
```

Train the two checkpoints, then reproduce the headline measurements:

```bash
python -m nef.train
python -m nef.bench --quality-floor 0.99 --objective throughput --publish docs/report

python -m nef.transformer.train
python -m nef.transformer.choice_synthesis --quality-floor 0.99 --publish docs/report
python -m nef.transformer.choice_repeat --quality-floor 0.99 --publish docs/report
```

Every other command, including the layer checks, the dual-kernel re-times, and the CUDA protocols, is in the [command index](docs/commands.md). PyTorch, Matplotlib, and NVML are optional extras (`parity`, `plot`, `gpu`). A measured CUDA table also needs a CUDA device.

The review app presents the published tables:

```bash
cd web
npm install
npm run dev
```

It serves at `http://127.0.0.1:4317`.

## Repository layout

```text
src/nef/nn/          network primitives, starting with one neuron
src/nef/data/        Fashion-MNIST
src/nef/convert/     INT8, structured pruning, low-rank
src/nef/bench/       one measurement protocol for every configuration
src/nef/frontier/    Pareto plot and the quality-floor choice
src/nef/gpu/         CUDA timing, VRAM, NVML utilization and energy
src/nef/transformer/ tiny Fashion-MNIST patch transformer
web/                 review app for the published measurements
docs/commands.md     every measurement command
docs/learning/       derivations
docs/report/         measured notes
docs/specs/          specifications pinned before each run
experiments/runs/    gitignored outputs
```

## License

[MIT](LICENSE)
