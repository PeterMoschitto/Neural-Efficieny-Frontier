"""Validation split and the frozen checkpoint round trip."""

from pathlib import Path

import numpy as np
import pytest

from nef.nn.mlp import initialize_mlp
from nef.train import (
    EpochRecord,
    TrainConfig,
    TrainedModel,
    load_checkpoint,
    save_checkpoint,
    split_train_validation,
)


def test_validation_holds_out_the_last_examples_of_every_class():
    images = np.arange(20, dtype=np.float64).reshape(20, 1)
    labels = np.array([0] * 10 + [1] * 10)
    train_x, train_y, val_x, val_y = split_train_validation(
        images, labels, validation_size=4, n_classes=2
    )
    assert train_y.tolist().count(0) == 8
    assert train_y.tolist().count(1) == 8
    assert val_y.tolist() == [0, 0, 1, 1]
    # Class 0 keeps file rows 8 and 9. Class 1 keeps file rows 18 and 19.
    assert val_x[:, 0].tolist() == [8.0, 9.0, 18.0, 19.0]
    assert train_x[:, 0].tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17]


def test_checkpoint_round_trip_restores_weights_and_metrics(tmp_path: Path):
    params = initialize_mlp(seed=0)
    model = TrainedModel(
        params=params,
        config=TrainConfig(seed=0, epochs=2, batch_size=32, learning_rate=0.001, patience=3),
        history=(
            EpochRecord(1, 2.3, 0.12, 2.28, 0.13),
            EpochRecord(2, 1.4, 0.55, 1.5, 0.51),
        ),
        best_epoch=2,
        test_loss=1.45,
        test_accuracy=0.52,
    )
    path = tmp_path / "baseline.npz"
    save_checkpoint(path, model)
    loaded = load_checkpoint(path)
    assert loaded.best_epoch == 2
    assert loaded.test_accuracy == pytest.approx(0.52)
    assert loaded.test_loss == pytest.approx(1.45)
    assert loaded.config.seed == 0
    assert loaded.config.batch_size == 32
    assert loaded.history[1].val_accuracy == pytest.approx(0.51)
    assert loaded.params.weights[0] == pytest.approx(params.weights[0])
    assert loaded.params.biases[-1] == pytest.approx(params.biases[-1])
    loaded.params.weights[0][0, 0] = 123.0
    assert params.weights[0][0, 0] != pytest.approx(123.0)
