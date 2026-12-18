"""No dataset download or GPU required."""
import math
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from projects.dashboard_registry import mnist
from projects.mnist import experiment


class MnistTests(unittest.TestCase):
    def test_missing_dependency(self):
        with patch("projects.dashboard_registry.find_spec", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "PyTorch"):
                mnist()

    @unittest.skipUnless(find_spec("torch"), "optional CPU PyTorch dependency")
    def test_training(self):
        labels = np.arange(1200) % 10
        images = np.zeros((len(labels), 28, 28), dtype=np.uint8)
        images[np.arange(len(labels)), labels, :] = 255
        with patch.object(experiment, "dataset", return_value=(images, labels)):
            for model, optimizer, rate in (("mlp", "adam", .001), ("linear", "sgd", .05)):
                with self.subTest(model=model):
                    rows = []
                    result = mnist(train_size=200, epochs=2, batch_size=32, model=model,
                                   optimizer=optimizer, learning_rate=rate, seed=42,
                                   progress=rows.append)
                    self.assertEqual(rows, result["metrics"]["history"])
                    self.assertEqual([r["epoch"] for r in rows], [1, 2])
                    for row in rows:
                        for split in ("train", "validation"):
                            self.assertTrue(math.isfinite(row[split]["loss"]))
                            self.assertTrue(0 <= row[split]["accuracy"] <= 1)
                    self.assertLess(rows[1]["validation"]["loss"], rows[0]["validation"]["loss"])
                    counts = np.array(result["metrics"]["confusion_matrix"])
                    self.assertEqual(counts.shape, (10, 10))
                    self.assertEqual(counts.sum(), 1000)
                    self.assertEqual(counts.trace() / 1000, rows[-1]["validation"]["accuracy"])
                    self.assertTrue(result["plot"].startswith("iVBOR"))
