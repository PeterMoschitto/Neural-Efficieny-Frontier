"""Split a Fashion-MNIST image into non-overlapping patches."""

from __future__ import annotations

import numpy as np

Array = np.ndarray

IMAGE_SIZE = 28
PATCH_SIZE = 7
PATCHES_PER_SIDE = IMAGE_SIZE // PATCH_SIZE
N_PATCHES = PATCHES_PER_SIDE * PATCHES_PER_SIDE
PATCH_DIM = PATCH_SIZE * PATCH_SIZE


def extract_patches(images: Array, patch_size: int = PATCH_SIZE) -> Array:
    """Return patches with shape ``(batch, n_patches, patch_dim)``.

    ``images`` may be ``(batch, 784)`` or ``(batch, 28, 28)``. Patches are in
    row-major order over the grid.
    """
    batch = np.asarray(images, dtype=np.float64)
    if batch.ndim == 2 and batch.shape[1] == IMAGE_SIZE * IMAGE_SIZE:
        batch = batch.reshape(batch.shape[0], IMAGE_SIZE, IMAGE_SIZE)
    if batch.ndim != 3 or batch.shape[1] != IMAGE_SIZE or batch.shape[2] != IMAGE_SIZE:
        raise ValueError(
            f"images must be (batch, 784) or (batch, 28, 28), got {batch.shape}"
        )
    if IMAGE_SIZE % patch_size != 0:
        raise ValueError(f"image size {IMAGE_SIZE} is not divisible by {patch_size}")
    side = IMAGE_SIZE // patch_size
    # (batch, side, patch, side, patch) → (batch, side, side, patch, patch)
    grid = batch.reshape(batch.shape[0], side, patch_size, side, patch_size)
    grid = grid.transpose(0, 1, 3, 2, 4)
    return grid.reshape(batch.shape[0], side * side, patch_size * patch_size)
