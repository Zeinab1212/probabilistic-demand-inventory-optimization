"""Run from the repository root with python -m unittest test_retail."""
import unittest
from pathlib import Path
import numpy as np
from retail_study import MODELS, choose, targets, paired_interval, load_csv


class RetailTests(unittest.TestCase):
    def test_panel(self):
        panel = load_csv(Path("retail_daily.csv"))
        self.assertEqual(panel.shape, (7460, 3))
        self.assertTrue(panel.groupby("sku").size().eq(373).all())

    def test_future_changes_do_not_change_today(self):
        y = np.arange(200, dtype=float) % 17
        other = y.copy()
        other[180:] += 500
        for model in MODELS.values():
            a = targets(y, model, 170, 4)
            b = targets(other, model, 170, 4)
            np.testing.assert_allclose(a[:11], b[:11])

    def test_penalty_changes_decision(self):
        data = np.zeros((3, 56, 4))
        data[1, :, 1] = 1
        data[2, :, 0] = 10
        self.assertEqual(choose(data, 2), 1)
        self.assertEqual(choose(data, 12), 2)

    def test_constant_pair(self):
        np.testing.assert_allclose(paired_interval(np.ones(56)), [56, 56])
