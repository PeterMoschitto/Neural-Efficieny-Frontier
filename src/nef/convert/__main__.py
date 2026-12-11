"""Convert the frozen baseline and print one row per configuration.

Fractions, the recovery cap, and the learning rate are fixed here. The test
set is scored after those choices, once per configuration. It is not used to
pick a fraction or a step count.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nef.convert.int8 import dequantize_network, forward_int8, quantize_network, stored_bytes
from nef.convert.low_rank import low_rank
from nef.convert.prune import structured_prune
from nef.convert.recover import RECOVERY_LEARNING_RATE, RECOVERY_STEPS, recover
from nef.data.fashion_mnist import load_fashion_mnist
from nef.nn.metrics import loss_and_accuracy
from nef.nn.mlp import MLPParameters, count_parameters, dominant_flops, parameter_bytes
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
    rows: list[tuple[str, MLPParameters | None, str]] = [("baseline", baseline, "float")]

    quantized = quantize_network(baseline)
    rows.append(("int8 dequant", dequantize_network(quantized), "dequant"))
    rows.append(("int8 scaled", None, "scaled"))

    pruned: dict[float, MLPParameters] = {}
    recovered_pruned: dict[float, MLPParameters] = {}
    for fraction in (0.1, 0.2, 0.3):
        converted = structured_prune(baseline, fraction)
        pruned[fraction] = converted
        rows.append((f"prune {fraction:.0%}", converted, "float"))
        tuned = recover(converted, train_x, train_y, steps=args.recovery_steps)
        recovered_pruned[fraction] = tuned
        rows.append((f"prune {fraction:.0%} + recover", tuned, "float"))

    factored: dict[float, MLPParameters] = {}
    recovered_factored: dict[float, MLPParameters] = {}
    for fraction in (0.5, 0.25):
        converted = low_rank(baseline, fraction)
        factored[fraction] = converted
        rows.append((f"low-rank {fraction:g}", converted, "float"))
        tuned = recover(converted, train_x, train_y, steps=args.recovery_steps)
        recovered_factored[fraction] = tuned
        rows.append((f"low-rank {fraction:g} + recover", tuned, "float"))

    rows.append(("prune 20% + low-rank 0.5", low_rank(pruned[0.2], 0.5), "float"))
    rows.append(
        (
            "prune 20% + low-rank 0.5 + recover",
            recover(low_rank(pruned[0.2], 0.5), train_x, train_y, steps=args.recovery_steps),
            "float",
        )
    )
    rows.append(("int8 of prune 20% + recover", dequantize_network(quantize_network(recovered_pruned[0.2])), "float"))
    rows.append(
        ("int8 of low-rank 0.5 + recover", dequantize_network(quantize_network(recovered_factored[0.5])), "float")
    )

    header = (
        f"{'config':<36} {'params':>8} {'bytes':>10} {'flops':>10} "
        f"{'val_acc':>8} {'test_acc':>8} {'agree':>8}"
    )
    print(header, flush=True)
    print(
        f"recovery steps {args.recovery_steps}  lr {RECOVERY_LEARNING_RATE:g}  "
        f"baseline is not modified",
        flush=True,
    )
    for name, params, kind in rows:
        if name == "int8 scaled":
            metrics = _score_int8(quantized, val_x, val_y, dataset.test_images, dataset.test_labels, baseline)
            byte_count = stored_bytes(quantized)
            flops = dominant_flops(dequantize_network(quantized))
            param_count = count_parameters(dequantize_network(quantized))
        else:
            assert params is not None
            metrics = _score(params, val_x, val_y, dataset.test_images, dataset.test_labels, baseline)
            byte_count = parameter_bytes(params) if kind == "float" else stored_bytes(quantized)
            if name.startswith("int8 of"):
                byte_count = stored_bytes(quantize_network(params))
            flops = dominant_flops(params)
            param_count = count_parameters(params)
        print(
            f"{name:<36} {param_count:8d} {byte_count:10d} {flops:10d} "
            f"{metrics[0]:8.4f} {metrics[1]:8.4f} {metrics[2]:8.4f}",
            flush=True,
        )


def _score(params, val_x, val_y, test_x, test_y, baseline):
    _val_loss, val_accuracy = loss_and_accuracy(val_x, val_y, params)
    _test_loss, test_accuracy = loss_and_accuracy(test_x, test_y, params)
    return val_accuracy, test_accuracy, _agreement(test_x, params, baseline)


def _score_int8(network, val_x, val_y, test_x, test_y, baseline):
    val_accuracy = _int8_accuracy(val_x, val_y, network)
    test_accuracy = _int8_accuracy(test_x, test_y, network)
    return val_accuracy, test_accuracy, _int8_agreement(test_x, network, baseline)


def _int8_accuracy(x, labels, network) -> float:
    correct = 0
    for start in range(0, x.shape[0], 512):
        stop = min(start + 512, x.shape[0])
        probabilities = forward_int8(x[start:stop], network, path="scaled").probabilities
        correct += int(np.sum(np.argmax(probabilities, axis=1) == labels[start:stop]))
    return correct / x.shape[0]


def _agreement(x, params, baseline) -> float:
    matched = 0
    for start in range(0, x.shape[0], 512):
        stop = min(start + 512, x.shape[0])
        from nef.nn.mlp import forward

        left = np.argmax(forward(x[start:stop], params).probabilities, axis=1)
        right = np.argmax(forward(x[start:stop], baseline).probabilities, axis=1)
        matched += int(np.sum(left == right))
    return matched / x.shape[0]


def _int8_agreement(x, network, baseline) -> float:
    matched = 0
    for start in range(0, x.shape[0], 512):
        stop = min(start + 512, x.shape[0])
        from nef.nn.mlp import forward

        left = np.argmax(forward_int8(x[start:stop], network, path="scaled").probabilities, axis=1)
        right = np.argmax(forward(x[start:stop], baseline).probabilities, axis=1)
        matched += int(np.sum(left == right))
    return matched / x.shape[0]


if __name__ == "__main__":
    main()
