"""Convert the frozen baseline and print one row per configuration.

Fractions, the recovery cap, and the learning rate live in the shared grid.
The test set is scored after those choices, once per configuration. It is not
used to pick a fraction or a step count. Timing is ``python -m nef.bench``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nef.bench.protocol import agreement_of, predict_configuration, stored_byte_count
from nef.convert.grid import build_configurations
from nef.convert.recover import RECOVERY_LEARNING_RATE, RECOVERY_STEPS
from nef.data.fashion_mnist import load_fashion_mnist
from nef.nn.mlp import count_parameters, dominant_flops
from nef.train import load_checkpoint, split_train_validation


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Convert the frozen Fashion-MNIST baseline.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("experiments/runs/fashion-mnist-baseline.npz"),
    )
    parser.add_argument("--recovery-steps", type=int, default=RECOVERY_STEPS)
    args = parser.parse_args(argv)

    dataset = load_fashion_mnist(args.data_dir)
    baseline = load_checkpoint(args.checkpoint).params
    train_x, train_y, val_x, val_y = split_train_validation(
        dataset.train_images, dataset.train_labels, validation_size=5_000
    )
    configs = build_configurations(baseline, train_x, train_y, recovery_steps=args.recovery_steps)
    baseline_predict = predict_configuration(configs[0])

    print(
        f"{'config':<36} {'params':>8} {'bytes':>10} {'flops':>10} "
        f"{'val_acc':>8} {'test_acc':>8} {'agree':>8}",
        flush=True,
    )
    print(
        f"recovery steps {args.recovery_steps}  lr {RECOVERY_LEARNING_RATE:g}  "
        f"baseline is not modified",
        flush=True,
    )
    for config in configs:
        predict = predict_configuration(config)
        val_accuracy = _accuracy(predict, val_x, val_y)
        test_accuracy = _accuracy(predict, dataset.test_images, dataset.test_labels)
        agreement = agreement_of(predict, baseline_predict, dataset.test_images)
        print(
            f"{config.name:<36} {count_parameters(config.params):8d} "
            f"{stored_byte_count(config):10d} {dominant_flops(config.params):10d} "
            f"{val_accuracy:8.4f} {test_accuracy:8.4f} {agreement:8.4f}",
            flush=True,
        )


def _accuracy(predict, images, labels) -> float:
    correct = 0
    for start in range(0, images.shape[0], 512):
        stop = min(start + 512, images.shape[0])
        probabilities = predict(images[start:stop])
        correct += int(np.sum(np.argmax(probabilities, axis=1) == labels[start:stop]))
    return correct / images.shape[0]


if __name__ == "__main__":
    main()
