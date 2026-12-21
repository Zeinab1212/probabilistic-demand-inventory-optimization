"""Regression tests for forecasting boundaries and physical inventory accounting."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from supply_decisions.data import synthetic_demand, validate_input
from supply_decisions.forecasting import calibrate, forecast_paths, pinball
from supply_decisions.inventory import InventoryConfig, simulate, summarize
from supply_decisions.experiment import run


class InventoryTests(unittest.TestCase):
    def test_lead_time_and_lost_sales(self):
        r = simulate(np.array([2, 2, 2, 2]), np.array([5, 5, 5, 5]), 0, InventoryConfig(2))
        self.assertEqual(list(r.received[:3]), [0, 0, 5])
        self.assertEqual(list(r.lost_sales[:3]), [2, 2, 0])
        self.assertEqual(r.on_hand.iloc[2], 3)

    def test_no_negative_inventory_or_invented_units(self):
        d = np.array([3, 0, 8, 2, 4, 1])
        r = simulate(d, np.repeat(8, len(d)), 4, InventoryConfig())
        self.assertTrue((r.on_hand >= 0).all())
        np.testing.assert_array_equal(r.sales + r.lost_sales, d)
        self.assertEqual(4 + r.received.sum() - r.sales.sum(), r.on_hand.iloc[-1])
        self.assertEqual(r.order.sum() - r.received.sum(), r.pipeline.iloc[-1])
        self.assertAlmostEqual(r.total_cost.sum(), r.holding_cost.sum() + r.lost_sale_cost.sum() + r.ordering_cost.sum())
        self.assertLessEqual(summarize(r)["fill_rate"], 1.0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            simulate(np.array([-1]), np.array([2]), 1, InventoryConfig())


class ForecastTests(unittest.TestCase):
    def test_calibration_no_future_leakage(self):
        d = np.arange(120, dtype=float) % 7
        paths = forecast_paths(d, 4, 56, "seasonal_naive")
        f = calibrate(d, paths, 95, 0.9)
        changed = d.copy()
        changed[95:] = 9999
        altered_paths = forecast_paths(changed, 4, 56, "seasonal_naive")
        self.assertEqual(f, calibrate(changed, altered_paths, 95, 0.9))

    def test_constant_series(self):
        d = np.repeat(4.0, 120)
        paths = forecast_paths(d, 4, 56, "seasonal_naive")
        f = calibrate(d, paths, 100, 0.9)
        self.assertEqual(f.point_total, 16.0)
        self.assertEqual(f.quantile_total, 16.0)

    def test_pinball(self):
        self.assertAlmostEqual(pinball(10, 8, 0.9), 1.8)
        self.assertAlmostEqual(pinball(8, 10, 0.9), 0.2)


class DataAndIntegrationTests(unittest.TestCase):
    def test_reproducibility(self):
        pd.testing.assert_frame_equal(synthetic_demand(7), synthetic_demand(7))

    def test_duplicate_and_gap_errors(self):
        d = synthetic_demand(n_skus=1)
        with self.assertRaises(ValueError):
            validate_input(pd.concat([d, d.iloc[[0]]]))
        with self.assertRaises(ValueError):
            validate_input(d.drop(index=3))

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            metric, forecasts = run(synthetic_demand(days=160, n_skus=1), path,
                                    test_days=28, models=("seasonal_naive",))
            self.assertEqual(len(metric), 2)
            self.assertEqual(len(forecasts), 1)
            self.assertTrue((metric.fill_rate.between(0, 1)).all())
            self.assertTrue((path / "decision_comparison.png").exists())
            self.assertTrue((path / "rolling_forecasts.csv").exists())


if __name__ == "__main__":
    unittest.main()
