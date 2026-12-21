"""CLI: rolling-origin forecast evaluation and inventory decision experiment."""
from __future__ import annotations

import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import load_csv, synthetic_demand, validate_input
from .forecasting import calibrate, forecast_paths, pinball
from .inventory import InventoryConfig, simulate, summarize


def run(
    data: pd.DataFrame, output: Path, test_days: int = 56, service_quantile: float = 0.90,
    config: InventoryConfig = InventoryConfig(), models: tuple[str, ...] = ("seasonal_naive", "auto_ets"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate every model/policy on identical holdout demand."""
    if test_days < 1 or not 0 < service_quantile < 1:
        raise ValueError("Invalid holdout or quantile.")
    h = config.lead_time + 1  # protection period = lead time + daily review interval
    data = validate_input(data)
    decision_records: list[pd.DataFrame] = []
    forecast_records: list[dict] = []
    for sku, group in data.groupby("sku", sort=True):
        demand = group["demand"].to_numpy(dtype=float)
        start = len(demand) - test_days
        if start < 56 + h + 20 or test_days < h:
            raise ValueError(f"{sku}: insufficient history or holdout for this experiment.")
        initial = int(np.ceil(demand[start - 28:start].mean() * h))
        for model in models:
            paths = forecast_paths(demand, h, first_origin=56, model=model)
            forecasts = [calibrate(demand, paths, t, service_quantile) for t in range(start, len(demand))]
            point_targets = np.array([f.point_total for f in forecasts])
            risk_targets = np.array([f.quantile_total for f in forecasts])
            for t, f in zip(range(start, len(demand)), forecasts):
                if t + h > len(demand):
                    continue  # full future window must lie within observed holdout
                actual = float(demand[t:t + h].sum())
                forecast_records.append({
                    "sku": sku, "model": model, "date": group["date"].iloc[t],
                    "actual": actual, "point": f.point_total, "quantile_forecast": f.quantile_total,
                    "abs_error": abs(actual - f.point_total),
                    "pinball": pinball(actual, f.quantile_total, service_quantile),
                    "covered": int(actual <= f.quantile_total),
                    "calibration_paths": f.calibration_count,
                })
            for policy, targets in (("point", point_targets), ("quantile", risk_targets)):
                stream = simulate(demand[start:], targets, initial, config)
                stream["date"] = group["date"].iloc[start:].to_numpy()
                stream["sku"] = sku
                stream["model"] = model
                stream["policy"] = policy
                decision_records.append(stream)
    inventory = pd.concat(decision_records, ignore_index=True)
    forecasts_df = pd.DataFrame(forecast_records)
    metrics = pd.DataFrame([
        {"model": model, "policy": policy, **summarize(group)}
        for (model, policy), group in inventory.groupby(["model", "policy"], sort=True)
    ])
    forecast_metrics = forecasts_df.groupby("model", as_index=False).agg(
        lead_time_mae=("abs_error", "mean"), quantile_pinball=("pinball", "mean"),
        empirical_coverage=("covered", "mean"), evaluated_origins=("covered", "size"),
    )
    output.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(output / "daily_inventory.csv", index=False, float_format="%.6f")
    forecasts_df.to_csv(output / "rolling_forecasts.csv", index=False, float_format="%.6f")
    metrics.to_csv(output / "policy_metrics.csv", index=False, float_format="%.6f")
    forecast_metrics.to_csv(output / "forecast_metrics.csv", index=False, float_format="%.6f")
    meta = {
        "test_days": test_days, "protection_period_days": h,
        "target_quantile": service_quantile, "inventory_config": vars(config),
        "n_skus": int(data["sku"].nunique()), "models": list(models),
    }
    (output / "experiment_config.json").write_text(json.dumps(meta, indent=2) + "\n")
    plot_results(metrics, forecasts_df, output)
    return metrics, forecast_metrics


def plot_results(metrics: pd.DataFrame, forecasts: pd.DataFrame, output: Path) -> None:
    labels = [f"{m.replace('_', ' ').title()}\n{p.title()}" for m, p in zip(metrics.model, metrics.policy)]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), constrained_layout=True)
    colors = ["#5d85a7", "#d27d59", "#889d74"]
    bottom = np.zeros(len(metrics))
    for column, label, color in zip(
        ["holding_cost", "lost_sale_cost", "ordering_cost"],
        ["Holding", "Lost sales", "Ordering"], colors
    ):
        vals = metrics[column].to_numpy()
        axes[0].bar(labels, vals, bottom=bottom, color=color, label=label)
        bottom += vals
    axes[0].set_ylabel("Total cost (illustrative currency units)")
    axes[0].set_title("Cost by forecast and inventory policy")
    axes[0].legend(frameon=False)
    axes[1].bar(labels, 100 * metrics.fill_rate, color="#5d85a7")
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Unit fill rate (%)")
    axes[1].set_title("Demand served")
    for x, v in enumerate(100 * metrics.fill_rate):
        axes[1].text(x, v + 1, f"{v:.1f}%", ha="center", fontsize=9)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=8)
    fig.savefig(output / "decision_comparison.png", dpi=170)
    plt.close(fig)
    sku = forecasts["sku"].iloc[0]
    model = "auto_ets" if "auto_ets" in forecasts["model"].unique() else forecasts["model"].iloc[0]
    sample = forecasts.loc[(forecasts["sku"] == sku) & (forecasts["model"] == model)]
    fig, ax = plt.subplots(figsize=(9.5, 3.5), constrained_layout=True)
    dates = pd.to_datetime(sample["date"])
    ax.plot(dates, sample["actual"], color="#293b4c", label="Realized protection-period demand", linewidth=1.5)
    ax.plot(dates, sample["point"], color="#5d85a7", label="Point forecast")
    ax.plot(dates, sample["quantile_forecast"], color="#d27d59", label="Empirical upper quantile")
    ax.set_title(f"{sku} | {model.replace('_', ' ').title()}")
    ax.set_ylabel("Units")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "forecast_example.png", dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Optional daily SKU demand CSV.")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-days", type=int, default=56)
    parser.add_argument("--quantile", type=float, default=0.90)
    parser.add_argument("--lead-time", type=int, default=3)
    parser.add_argument("--holding-cost", type=float, default=0.35)
    parser.add_argument("--lost-sale-cost", type=float, default=12)
    parser.add_argument("--order-cost", type=float, default=3)
    parser.add_argument("--seasonal-only", action="store_true", help="Fast baseline without AutoETS.")
    args = parser.parse_args()
    data = load_csv(args.csv) if args.csv else synthetic_demand(seed=args.seed)
    models = ("seasonal_naive",) if args.seasonal_only else ("seasonal_naive", "auto_ets")
    cfg = InventoryConfig(args.lead_time, args.holding_cost, args.lost_sale_cost, args.order_cost)
    metrics, forecast_metrics = run(data, args.output, args.test_days, args.quantile, cfg, models)
    print("Inventory policy comparison")
    print(metrics.to_string(index=False))
    print("\nForecast quality")
    print(forecast_metrics.to_string(index=False))
    (args.output / "data_source.json").write_text(json.dumps(
        {"source": "external CSV" if args.csv else "synthetic", "seed": None if args.csv else args.seed},
        indent=2,
    ) + "\n")


if __name__ == "__main__":
    main()
