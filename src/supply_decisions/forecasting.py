"""Rolling-origin lead-time demand forecasts and empirical calibration.

At origin t, forecasts use only demand observed before t. Calibration uses
only past forecast paths whose entire protection period is now observed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from statsforecast.models import AutoETS, SeasonalNaive


@dataclass(frozen=True)
class Forecast:
    point_total: float
    quantile_total: float
    calibration_count: int


def forecast_paths(demand: np.ndarray, horizon: int, first_origin: int, model: str) -> np.ndarray:
    """Return one point-forecast path per origin; early unavailable rows are NaN."""
    demand = np.asarray(demand, dtype=float)
    if demand.ndim != 1 or not np.isfinite(demand).all() or (demand < 0).any():
        raise ValueError("Demand must be a nonnegative finite one-dimensional array.")
    if not 1 <= horizon <= len(demand) or not 14 <= first_origin < len(demand):
        raise ValueError("Invalid horizon or first origin.")
    if model not in {"seasonal_naive", "auto_ets"}:
        raise ValueError(f"Unknown forecasting model: {model}")
    result = np.full((len(demand), horizon), np.nan)
    for t in range(first_origin, len(demand)):
        estimator = (
            SeasonalNaive(season_length=7)
            if model == "seasonal_naive"
            else AutoETS(season_length=7, model="ZZZ")
        )
        mean = estimator.forecast(y=demand[:t], h=horizon)["mean"]
        result[t] = np.maximum(0.0, np.asarray(mean, dtype=float))
    return result


def calibrate(
    demand: np.ndarray, paths: np.ndarray, t: int, quantile: float, window: int = 120
) -> Forecast:
    """Build empirical scenarios from completed historical error paths.

    Entire multi-step residual vectors are retained so temporal error
    dependence is not destroyed by independently sampling each horizon.
    The empirical distribution is an approximation, not a coverage guarantee.
    """
    if not 0 < quantile < 1:
        raise ValueError("Quantile must be strictly between zero and one.")
    if paths.ndim != 2 or not 0 <= t < len(demand) or len(paths) != len(demand):
        raise ValueError("Forecast paths and origin do not align with demand.")
    h = paths.shape[1]
    if not np.isfinite(paths[t]).all():
        raise ValueError("Forecast is not available at this origin.")
    eligible = [
        k for k in range(max(0, t - h - window + 1), t - h + 1)
        if np.isfinite(paths[k]).all()
    ]
    if len(eligible) < 20:
        raise ValueError("At least 20 completed residual paths are required.")
    residuals = np.stack([demand[k:k + h] - paths[k] for k in eligible])
    scenarios = np.maximum(0.0, paths[t] + residuals).sum(axis=1)
    return Forecast(
        point_total=float(paths[t].sum()),
        quantile_total=float(np.quantile(scenarios, quantile, method="higher")),
        calibration_count=len(eligible),
    )


def pinball(actual: float, forecast: float, quantile: float) -> float:
    error = actual - forecast
    return float(max(quantile * error, (quantile - 1) * error))
