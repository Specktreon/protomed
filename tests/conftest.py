"""Tests run on CPU, offline, on a tiny synthetic dataset stored in the same format as the real one."""

import numpy as np
import pytest

from protomed.data import CLASS_NAMES, SPLITS


@pytest.fixture(scope="session")
def data_root(tmp_path_factory):
    """8 classes, each with its own colour, so that even a tiny model has something to learn."""
    root = tmp_path_factory.mktemp("bloodmnist_fake")
    rng = np.random.default_rng(0)
    colours = rng.integers(40, 215, size=(len(CLASS_NAMES), 3))
    for split, per_class in zip(SPLITS, (6, 2, 2)):
        labels = rng.permutation(np.repeat(np.arange(len(CLASS_NAMES)), per_class))
        noise = rng.integers(-40, 40, size=(len(labels), 64, 64, 3))
        np.save(root / f"{split}_images.npy", (colours[labels][:, None, None] + noise).astype(np.uint8))
        np.save(root / f"{split}_labels.npy", labels.astype(np.int64))
    return root
