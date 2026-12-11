"""The idx reader, checked against a gzip file built in the test."""

import gzip
import struct
from pathlib import Path

import numpy as np
import pytest

from nef.data.fashion_mnist import read_idx_images, read_idx_labels


def test_idx_images_are_flattened_and_scaled_to_unit_interval(tmp_path: Path):
    pixels = np.array([[[0, 255], [128, 64]], [[255, 0], [0, 0]]], dtype=np.uint8)
    path = tmp_path / "images.gz"
    _write_images(path, pixels)
    loaded = read_idx_images(path)
    assert loaded.shape == (2, 4)
    assert loaded[0] == pytest.approx(np.array([0.0, 1.0, 128 / 255, 64 / 255]))
    assert loaded[1, 0] == pytest.approx(1.0)


def test_idx_labels_are_integers(tmp_path: Path):
    path = tmp_path / "labels.gz"
    _write_labels(path, np.array([9, 0, 3], dtype=np.uint8))
    loaded = read_idx_labels(path)
    assert loaded.dtype == np.int64
    assert loaded.tolist() == [9, 0, 3]


def test_idx_reader_rejects_the_wrong_magic(tmp_path: Path):
    path = tmp_path / "labels.gz"
    payload = struct.pack(">II", 1234, 1) + bytes([0])
    with gzip.open(path, "wb") as handle:
        handle.write(payload)
    with pytest.raises(ValueError, match="magic"):
        read_idx_labels(path)


def _write_images(path: Path, images: np.ndarray) -> None:
    count, rows, cols = images.shape
    payload = struct.pack(">IIII", 2051, count, rows, cols) + images.astype(np.uint8).tobytes()
    with gzip.open(path, "wb") as handle:
        handle.write(payload)


def _write_labels(path: Path, labels: np.ndarray) -> None:
    payload = struct.pack(">II", 2049, labels.size) + labels.astype(np.uint8).tobytes()
    with gzip.open(path, "wb") as handle:
        handle.write(payload)
