"""Train and freeze the Fashion-MNIST patch transformer baseline."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nef.data.fashion_mnist import load_fashion_mnist
from nef.train import TrainConfig, split_train_validation
from nef.transformer.model import (
    TransformerParameters,
    backward,
    forward,
    initialize_transformer,
    loss_and_accuracy,
    parameter_list,
    parameters_from_list,
)
from nef.transformer.optim import ListAdam

Array = np.ndarray

CHECKPOINT_FORMAT = "nef-transformer-v1"


@dataclass(frozen=True)
class TransformerTrainConfig:
    seed: int = 0
    epochs: int = 20
    batch_size: int = 128
    learning_rate: float = 1e-3
    validation_size: int = 5_000
    patience: int = 4
    eval_batch_size: int = 256


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float
    val_accuracy: float


@dataclass(frozen=True)
class TrainedTransformer:
    params: TransformerParameters
    config: TransformerTrainConfig
    history: tuple[EpochRecord, ...]
    best_epoch: int
    test_loss: float
    test_accuracy: float


def train(
    train_images: Array,
    train_labels: Array,
    val_images: Array,
    val_labels: Array,
    config: TransformerTrainConfig | None = None,
) -> TrainedTransformer:
    """Train with Adam and early stopping on validation accuracy."""
    cfg = config or TransformerTrainConfig()
    params = initialize_transformer(seed=cfg.seed)
    arrays = parameter_list(params)
    optimizer = ListAdam(learning_rate=cfg.learning_rate)
    rng = np.random.default_rng(cfg.seed)
    history: list[EpochRecord] = []
    best_accuracy = -1.0
    best_arrays = [array.copy() for array in arrays]
    best_epoch = 0
    idle = 0

    for epoch in range(1, cfg.epochs + 1):
        order = rng.permutation(train_images.shape[0])
        for start in range(0, train_images.shape[0], cfg.batch_size):
            batch_idx = order[start : start + cfg.batch_size]
            if batch_idx.size == 0:
                continue
            current = parameters_from_list(arrays)
            cache = forward(train_images[batch_idx], current)
            grads = backward(cache, current, train_labels[batch_idx])
            arrays = optimizer.step(arrays, grads)
        current = parameters_from_list(arrays)
        train_loss, train_acc = loss_and_accuracy(
            train_images[: min(4096, train_images.shape[0])],
            train_labels[: min(4096, train_labels.shape[0])],
            current,
        )
        val_loss, val_acc = loss_and_accuracy(val_images, val_labels, current)
        history.append(
            EpochRecord(epoch, train_loss, train_acc, val_loss, val_acc)
        )
        print(
            f"epoch {epoch:02d}  train {train_acc:.4f}  val {val_acc:.4f}",
            flush=True,
        )
        if val_acc > best_accuracy:
            best_accuracy = val_acc
            best_arrays = [array.copy() for array in arrays]
            best_epoch = epoch
            idle = 0
        else:
            idle += 1
            if idle >= cfg.patience:
                break

    best = parameters_from_list(best_arrays)
    return TrainedTransformer(
        params=best,
        config=cfg,
        history=tuple(history),
        best_epoch=best_epoch,
        test_loss=0.0,
        test_accuracy=0.0,
    )


def save_checkpoint(path: Path, trained: TrainedTransformer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        "format": CHECKPOINT_FORMAT,
        "seed": trained.config.seed,
        "epochs": trained.config.epochs,
        "batch_size": trained.config.batch_size,
        "learning_rate": trained.config.learning_rate,
        "validation_size": trained.config.validation_size,
        "patience": trained.config.patience,
        "best_epoch": trained.best_epoch,
        "test_loss": trained.test_loss,
        "test_accuracy": trained.test_accuracy,
        "history_epoch": np.asarray([row.epoch for row in trained.history]),
        "history_train_loss": np.asarray([row.train_loss for row in trained.history]),
        "history_train_accuracy": np.asarray(
            [row.train_accuracy for row in trained.history]
        ),
        "history_val_loss": np.asarray([row.val_loss for row in trained.history]),
        "history_val_accuracy": np.asarray(
            [row.val_accuracy for row in trained.history]
        ),
    }
    for index, array in enumerate(parameter_list(trained.params)):
        payload[f"p{index}"] = array
    payload["n_params"] = len(parameter_list(trained.params))
    np.savez(path, **payload)


def load_checkpoint(path: Path) -> TrainedTransformer:
    with np.load(path, allow_pickle=False) as data:
        if str(data["format"]) != CHECKPOINT_FORMAT:
            raise ValueError(
                f"expected format {CHECKPOINT_FORMAT}, got {data['format']}"
            )
        n_params = int(data["n_params"])
        arrays = [data[f"p{index}"] for index in range(n_params)]
        params = parameters_from_list(arrays)
        config = TransformerTrainConfig(
            seed=int(data["seed"]),
            epochs=int(data["epochs"]),
            batch_size=int(data["batch_size"]),
            learning_rate=float(data["learning_rate"]),
            validation_size=int(data["validation_size"]),
            patience=int(data["patience"]),
        )
        history = tuple(
            EpochRecord(
                int(epoch),
                float(train_loss),
                float(train_acc),
                float(val_loss),
                float(val_acc),
            )
            for epoch, train_loss, train_acc, val_loss, val_acc in zip(
                data["history_epoch"],
                data["history_train_loss"],
                data["history_train_accuracy"],
                data["history_val_loss"],
                data["history_val_accuracy"],
            )
        )
        return TrainedTransformer(
            params=params,
            config=config,
            history=history,
            best_epoch=int(data["best_epoch"]),
            test_loss=float(data["test_loss"]),
            test_accuracy=float(data["test_accuracy"]),
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the Fashion-MNIST patch transformer.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/runs/fashion-mnist-transformer.npz"),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args(argv)
    dataset = load_fashion_mnist(args.data_dir)
    config = TransformerTrainConfig(seed=args.seed, epochs=args.epochs)
    train_x, train_y, val_x, val_y = split_train_validation(
        dataset.train_images,
        dataset.train_labels,
        validation_size=config.validation_size,
    )
    # Reuse the MLP TrainConfig field name compatibility for split only.
    _ = TrainConfig
    trained = train(train_x, train_y, val_x, val_y, config)
    test_loss, test_acc = loss_and_accuracy(
        dataset.test_images, dataset.test_labels, trained.params
    )
    trained = TrainedTransformer(
        params=trained.params,
        config=trained.config,
        history=trained.history,
        best_epoch=trained.best_epoch,
        test_loss=test_loss,
        test_accuracy=test_acc,
    )
    save_checkpoint(args.output, trained)
    print(
        f"wrote {args.output}  best_epoch={trained.best_epoch}  "
        f"test_accuracy={trained.test_accuracy:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
