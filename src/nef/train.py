"""Train the Fashion-MNIST MLP and freeze the baseline checkpoint.

The training images are split by class. Within each class, the last 500
examples in file order become validation, 5,000 images in total, and the
rest are trained on. The official 10,000-image test set is evaluated once,
after the best validation weights have been restored.

The optimizer is Adam. Each epoch shuffles only the training rows, with a
generator seeded by the run seed. Early stopping watches validation accuracy
and restores the best epoch. The saved file is those weights plus the metrics.
It does not contain Adam's moment buffers.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nef.data.fashion_mnist import load_fashion_mnist
from nef.nn.backward import backward
from nef.nn.metrics import loss_and_accuracy
from nef.nn.mlp import MLPParameters, initialize_mlp, layer_sizes
from nef.nn.optim import Adam

Array = np.ndarray

CHECKPOINT_FORMAT = "nef-checkpoint-v1"


@dataclass(frozen=True)
class TrainConfig:
    """Knobs that define one baseline run. The checkpoint stores them."""

    seed: int = 0
    epochs: int = 12
    batch_size: int = 128
    learning_rate: float = 1e-3
    validation_size: int = 5_000
    patience: int = 3
    eval_batch_size: int = 512


@dataclass(frozen=True)
class EpochRecord:
    """One completed epoch. ``epoch`` starts at 1."""

    epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float
    val_accuracy: float


@dataclass(frozen=True)
class TrainedModel:
    """Frozen baseline: the restored weights and the measurements around them."""

    params: MLPParameters
    config: TrainConfig
    history: tuple[EpochRecord, ...]
    best_epoch: int
    test_loss: float
    test_accuracy: float


def split_train_validation(
    images: Array,
    labels: Array,
    validation_size: int,
    n_classes: int = 10,
) -> tuple[Array, Array, Array, Array]:
    """Hold out the same number of file-order examples from every class.

    Returns ``train_images, train_labels, val_images, val_labels``. Within a
    class, the examples kept for validation are the last ones in the file.
    Both returned arrays stay in increasing file order. Epoch shuffling
    happens later, and only on the training rows.
    """
    if validation_size <= 0:
        raise ValueError(f"validation_size must be positive, got {validation_size}")
    if validation_size % n_classes != 0:
        raise ValueError(
            f"validation_size must be divisible by {n_classes}, got {validation_size}"
        )
    per_class = validation_size // n_classes
    class_ids = np.asarray(labels)
    train_parts: list[Array] = []
    val_parts: list[Array] = []
    for class_id in range(n_classes):
        found = np.flatnonzero(class_ids == class_id)
        if found.size <= per_class:
            raise ValueError(
                f"class {class_id} has {found.size} examples, "
                f"which is not enough to hold out {per_class}"
            )
        val_parts.append(found[-per_class:])
        train_parts.append(found[:-per_class])
    train_index = np.sort(np.concatenate(train_parts))
    val_index = np.sort(np.concatenate(val_parts))
    return images[train_index], class_ids[train_index], images[val_index], class_ids[val_index]


def train_fashion_mnist(
    train_images: Array,
    train_labels: Array,
    test_images: Array,
    test_labels: Array,
    config: TrainConfig | None = None,
) -> TrainedModel:
    """Train from the official training arrays and score the test set once."""
    config = TrainConfig() if config is None else config
    if config.epochs <= 0:
        raise ValueError(f"epochs must be positive, got {config.epochs}")
    if config.batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {config.batch_size}")
    if config.patience <= 0:
        raise ValueError(f"patience must be positive, got {config.patience}")

    train_x, train_y, val_x, val_y = split_train_validation(
        train_images, train_labels, config.validation_size
    )
    params = initialize_mlp(config.seed)
    optimizer = Adam(learning_rate=config.learning_rate)
    order = np.random.default_rng(config.seed)
    history: list[EpochRecord] = []
    best_params = params
    best_epoch = 0
    best_accuracy = -1.0
    epochs_without_improvement = 0

    for epoch in range(1, config.epochs + 1):
        params, train_loss = _run_epoch(
            train_x, train_y, params, optimizer, config.batch_size, order
        )
        _, train_accuracy = loss_and_accuracy(
            train_x, train_y, params, batch_size=config.eval_batch_size
        )
        val_loss, val_accuracy = loss_and_accuracy(
            val_x, val_y, params, batch_size=config.eval_batch_size
        )
        history.append(
            EpochRecord(epoch, train_loss, train_accuracy, val_loss, val_accuracy)
        )
        print(
            f"epoch {epoch:02d}  train loss {train_loss:.4f}  acc {train_accuracy:.4f}  "
            f"val loss {val_loss:.4f}  acc {val_accuracy:.4f}",
            flush=True,
        )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_epoch = epoch
            best_params = params
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                print(
                    f"early stop at epoch {epoch}; restored epoch {best_epoch}",
                    flush=True,
                )
                break

    test_loss, test_accuracy = loss_and_accuracy(
        test_images, test_labels, best_params, batch_size=config.eval_batch_size
    )
    print(
        f"test loss {test_loss:.4f}  acc {test_accuracy:.4f}  "
        f"(weights from epoch {best_epoch})",
        flush=True,
    )
    return TrainedModel(
        params=best_params,
        config=config,
        history=tuple(history),
        best_epoch=best_epoch,
        test_loss=test_loss,
        test_accuracy=test_accuracy,
    )


def save_checkpoint(path: Path | str, model: TrainedModel) -> None:
    """Write the frozen baseline. Parent directories are created."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    history = model.history
    payload: dict[str, np.ndarray] = {
        "format": np.array(CHECKPOINT_FORMAT),
        "seed": np.array(model.config.seed),
        "epochs": np.array(model.config.epochs),
        "batch_size": np.array(model.config.batch_size),
        "learning_rate": np.array(model.config.learning_rate),
        "validation_size": np.array(model.config.validation_size),
        "patience": np.array(model.config.patience),
        "eval_batch_size": np.array(model.config.eval_batch_size),
        "layer_sizes": np.array(layer_sizes()),
        "best_epoch": np.array(model.best_epoch),
        "test_loss": np.array(model.test_loss),
        "test_accuracy": np.array(model.test_accuracy),
        "history_epoch": np.array([record.epoch for record in history]),
        "history_train_loss": np.array([record.train_loss for record in history]),
        "history_train_accuracy": np.array([record.train_accuracy for record in history]),
        "history_val_loss": np.array([record.val_loss for record in history]),
        "history_val_accuracy": np.array([record.val_accuracy for record in history]),
    }
    for index, (weight, bias) in enumerate(zip(model.params.weights, model.params.biases)):
        payload[f"weight_{index}"] = weight
        payload[f"bias_{index}"] = bias
    np.savez(destination, **payload)


def load_checkpoint(path: Path | str) -> TrainedModel:
    """Read a checkpoint written by :func:`save_checkpoint`."""
    with np.load(path) as data:
        format_name = str(data["format"].item())
        if format_name != CHECKPOINT_FORMAT:
            raise ValueError(f"{path} has format {format_name}, expected {CHECKPOINT_FORMAT}")
        saved_sizes = tuple(int(size) for size in data["layer_sizes"])
        if saved_sizes != layer_sizes():
            raise ValueError(f"{path} has layer sizes {saved_sizes}, expected {layer_sizes()}")
        n_layers = len(saved_sizes) - 1
        params = MLPParameters(
            tuple(np.array(data[f"weight_{index}"]) for index in range(n_layers)),
            tuple(np.array(data[f"bias_{index}"]) for index in range(n_layers)),
        )
        history = tuple(
            EpochRecord(
                int(epoch),
                float(train_loss),
                float(train_accuracy),
                float(val_loss),
                float(val_accuracy),
            )
            for epoch, train_loss, train_accuracy, val_loss, val_accuracy in zip(
                data["history_epoch"],
                data["history_train_loss"],
                data["history_train_accuracy"],
                data["history_val_loss"],
                data["history_val_accuracy"],
            )
        )
        config = TrainConfig(
            seed=int(data["seed"]),
            epochs=int(data["epochs"]),
            batch_size=int(data["batch_size"]),
            learning_rate=float(data["learning_rate"]),
            validation_size=int(data["validation_size"]),
            patience=int(data["patience"]),
            eval_batch_size=int(data["eval_batch_size"]),
        )
        return TrainedModel(
            params=params,
            config=config,
            history=history,
            best_epoch=int(data["best_epoch"]),
            test_loss=float(data["test_loss"]),
            test_accuracy=float(data["test_accuracy"]),
        )


def minibatch_indices(
    count: int, batch_size: int, rng: np.random.Generator
) -> tuple[np.ndarray, ...]:
    """Return one shuffled epoch of index batches.

    The generator advances once, through a single permutation. A second
    generator created with the same seed produces the same batches. The
    PyTorch parity run uses this function so both trainers see the same order.
    """
    if count <= 0:
        raise ValueError(f"count must be positive, got {count}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    order = rng.permutation(count)
    return tuple(order[start : start + batch_size] for start in range(0, count, batch_size))


def _run_epoch(x, y, params, optimizer, batch_size: int, rng: np.random.Generator):
    batches = minibatch_indices(x.shape[0], batch_size, rng)
    total_loss = 0.0
    seen = 0
    for batch in batches:
        loss, grads = backward(x[batch], y[batch], params)
        params = optimizer.step(params, grads)
        total_loss += loss * batch.size
        seen += batch.size
    return params, total_loss / seen


def main(argv: list[str] | None = None) -> None:
    """Train the baseline and write ``experiments/runs/fashion-mnist-baseline.npz``."""
    parser = argparse.ArgumentParser(description="Train the Fashion-MNIST baseline and freeze it.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("experiments/runs/fashion-mnist-baseline.npz"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=3)
    args = parser.parse_args(argv)
    dataset = load_fashion_mnist(args.data_dir)
    model = train_fashion_mnist(
        dataset.train_images,
        dataset.train_labels,
        dataset.test_images,
        dataset.test_labels,
        TrainConfig(
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            patience=args.patience,
        ),
    )
    save_checkpoint(args.output, model)
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
