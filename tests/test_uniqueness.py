"""
Uniqueness tests.

| Copyright 2017-2026, Voxel51, Inc.
| `voxel51.com <https://voxel51.com/>`_
|
"""
import os
import unittest

import numpy as np
from PIL import Image

import eta.core.utils as etau

import fiftyone as fo
import fiftyone.brain as fob
import fiftyone.zoo as foz


def test_uniqueness():
    dataset = foz.load_zoo_dataset("cifar10", split="test")
    assert "uniqueness" not in dataset.get_field_schema()

    view = dataset.view().take(100)
    fob.compute_uniqueness(view)

    print(dataset)
    assert "uniqueness" in dataset.get_field_schema()


def test_gray():
    """Test default support for handling grayscale images."""
    with etau.TempDir() as tmpdir:
        rng = np.random.default_rng(51)
        for i in range(16):
            pixels = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
            Image.fromarray(pixels).save(
                os.path.join(tmpdir, "%02d.png" % i)
            )

        dataset = fo.Dataset.from_dir(tmpdir, fo.types.ImageDirectory)

        fob.compute_uniqueness(dataset)
        print(dataset)


if __name__ == "__main__":
    fo.config.show_progress_bars = True
    unittest.main(verbosity=2)
