"""Synthetic demo demand and a strict loader for external daily SKU data."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def synthetic_demand(seed: int = 42, days: int = 280, n_skus: int = 4) -> pd.DataFrame:
    """Create reproducible simulated demand; not real company or customer data."""
    if days < 160 or n_skus < 1:
        raise ValueError("Use at least 160 days and one SKU.")
    rng = np.random.default_rng(seed)
    frames = []
    dates = pd.date_range("2025-01-01", periods=days, freq="D")
    t = np.arange(days)
    for i in range(n_skus):
        base = 5 + 6 * i
        weekly = np.array([1.13, 1.12, 1.05, 1.0, 0.92, 0.63, 0.55])
        trend = 1 + (0.25 if i % 2 == 0 else -0.12) * t / days
        rate = base * weekly[t % 7] * trend
        rate = np.maximum(0.1, rate * np.exp(rng.normal(0, 0.22, days)))
        # A few unannounced demand shocks and a slower, intermittent item.
        rate *= np.where(rng.random(days) < 0.045, 2.8, 1.0)
        demand = rng.poisson(rate)
        if i == 0:
            demand[rng.random(days) < 0.22] = 0
        frames.append(pd.DataFrame({"sku": f"SKU-{i + 1:02d}", "date": dates, "demand": demand}))
    return pd.concat(frames, ignore_index=True)


def validate_input(data: pd.DataFrame) -> pd.DataFrame:
    required = {"sku", "date", "demand"}
    if not required.issubset(data.columns):
        raise ValueError("CSV requires sku,date,demand columns.")
    data = data.loc[:, ["sku", "date", "demand"]].copy()
    if data.empty or data["sku"].isna().any():
        raise ValueError("No SKU IDs or observations available.")
    data["date"] = pd.to_datetime(data["date"], errors="raise")
    data["demand"] = pd.to_numeric(data["demand"], errors="raise")
    if data["date"].isna().any() or not np.isfinite(data["demand"]).all():
        raise ValueError("Dates and demand must be valid and finite.")
    if (data["demand"] < 0).any() or not np.allclose(data["demand"], np.round(data["demand"])):
        raise ValueError("Demand must be nonnegative integer counts.")
    if data.duplicated(["sku", "date"]).any():
        raise ValueError("Duplicate SKU/date rows.")
    data = data.sort_values(["sku", "date"]).reset_index(drop=True)
    for sku, group in data.groupby("sku"):
        if not group["date"].diff().dropna().eq(pd.Timedelta(days=1)).all():
            raise ValueError(f"{sku}: missing dates; explicitly fill genuine zero-demand days.")
    data["demand"] = data["demand"].astype(int)
    return data


def load_csv(path: Path) -> pd.DataFrame:
    return validate_input(pd.read_csv(path))
