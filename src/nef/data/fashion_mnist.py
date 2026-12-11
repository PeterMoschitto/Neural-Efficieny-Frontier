"""Fashion-MNIST, stored as the official idx files.

Images are 28 by 28 grayscale. The loader flattens each one to 784 numbers
and scales the pixels from ``{0, …, 255}`` to ``[0, 1]``. Labels are integers
``0`` through ``9``. The official split is 60,000 training images and 10,000
test images. Holding out a validation set is the trainer's job, so this
loader does not do it.
"""

from __future__ import annotations

import gzip
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

Array = np.ndarray

CLASS_NAMES = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)

_BASE_URL = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"
_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
_IMAGE_MAGIC = 2051
_LABEL_MAGIC = 2049


@dataclass(frozen=True)
class FashionMNIST:
    """Official train and test arrays. Pixels are float64 in ``[0, 1]``."""

    train_images: Array
    train_labels: Array
    test_images: Array
    test_labels: Array


def load_fashion_mnist(root: Path | str = "data") -> FashionMNIST:
    """Read Fashion-MNIST from ``root``, downloading the idx files if needed."""
    directory = Path(root)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {name: _ensure_file(directory, filename) for name, filename in _FILES.items()}
    train_images = read_idx_images(paths["train_images"])
    train_labels = read_idx_labels(paths["train_labels"])
    test_images = read_idx_images(paths["test_images"])
    test_labels = read_idx_labels(paths["test_labels"])
    _check_split("train", train_images, train_labels, expected_count=60_000)
    _check_split("test", test_images, test_labels, expected_count=10_000)
    return FashionMNIST(train_images, train_labels, test_images, test_labels)


def read_idx_images(path: Path) -> Array:
    """Return flattened images of shape ``(count, rows * cols)``, scaled to ``[0, 1]``."""
    with gzip.open(path, "rb") as handle:
        header = handle.read(16)
        if len(header) != 16:
            raise ValueError(f"{path} is missing an idx image header")
        magic, count, rows, cols = struct.unpack(">IIII", header)
        if magic != _IMAGE_MAGIC:
            raise ValueError(f"{path} has image magic {magic}, expected {_IMAGE_MAGIC}")
        raw = np.frombuffer(handle.read(), dtype=np.uint8)
    expected = count * rows * cols
    if raw.size != expected:
        raise ValueError(f"{path} contains {raw.size} pixels, expected {expected}")
    return raw.reshape(count, rows * cols).astype(np.float64) / 255.0


def read_idx_labels(path: Path) -> Array:
    """Return integer class ids of shape ``(count,)``."""
    with gzip.open(path, "rb") as handle:
        header = handle.read(8)
        if len(header) != 8:
            raise ValueError(f"{path} is missing an idx label header")
        magic, count = struct.unpack(">II", header)
        if magic != _LABEL_MAGIC:
            raise ValueError(f"{path} has label magic {magic}, expected {_LABEL_MAGIC}")
        raw = np.frombuffer(handle.read(), dtype=np.uint8)
    if raw.size != count:
        raise ValueError(f"{path} contains {raw.size} labels, expected {count}")
    return raw.astype(np.int64)


def _ensure_file(directory: Path, filename: str) -> Path:
    path = directory / filename
    if path.is_file() and path.stat().st_size > 0:
        return path
    url = _BASE_URL + filename
    temporary = path.with_suffix(path.suffix + ".partial")
    try:
        urllib.request.urlretrieve(url, temporary)
    except OSError as error:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"could not download {url}") from error
    temporary.replace(path)
    return path


def _check_split(name: str, images: Array, labels: Array, expected_count: int) -> None:
    if images.shape != (expected_count, 784):
        raise ValueError(f"{name} images have shape {images.shape}, expected {(expected_count, 784)}")
    if labels.shape != (expected_count,):
        raise ValueError(f"{name} labels have shape {labels.shape}, expected {(expected_count,)}")
    if np.any(labels < 0) or np.any(labels >= len(CLASS_NAMES)):
        raise ValueError(f"{name} labels fall outside 0..{len(CLASS_NAMES) - 1}")
