"""Chronological policy selection and paired evaluation on UCI retail sales."""
from pathlib import Path
import numpy as np
import pandas as pd
from statsforecast.models import SeasonalNaive, WindowAverage
from supply_decisions.data import load_csv
from supply_decisions.inventory import InventoryConfig, simulate

DAYS = 56
GRID = (0.50, 0.75, 0.90, 0.95, 0.98)
MODELS = {"Weekly naive": SeasonalNaive(7), "Mean 7d": WindowAverage(7),
          "Mean 28d": WindowAverage(28)}


def targets(y, model, start, horizon):
    """Add completed error paths to today's forecast, preserving dependence."""
    paths = {}
    out = []
    for t in range(start - 119 - horizon, len(y)):
        paths[t] = model.forecast(y=y[:t], h=horizon)["mean"]
        if t < start:
            continue
        past = range(t - horizon - 119, t - horizon + 1)
        errors = np.stack([y[k:k+horizon] - paths[k] for k in past])
        scenarios = np.maximum(0, paths[t] + errors).sum(axis=1)
        out.append([paths[t].sum(), *np.quantile(scenarios, GRID, method="higher")])
    return np.array(out)


def evaluate(panel, model, lead):
    """Return policy x date totals across SKUs for both evaluation periods."""
    config = InventoryConfig(lead_time=lead)
    totals = np.zeros((2, 1 + len(GRID), DAYS, 4))
    for _, group in panel.groupby("sku"):
        y = group.demand.to_numpy(float)
        start = len(y) - 2 * DAYS
        plans = targets(y, model, start, lead + 1)
        for period in (0, 1):
            offset = period * DAYS
            t = start + offset
            initial = int(np.ceil(y[t-28:t].mean() * (lead + 1)))
            for i, plan in enumerate(plans[offset:offset+DAYS].T):
                r = simulate(y[t:t+DAYS], plan, initial, config)
                totals[period, i] += r[["on_hand", "lost_sales", "ordering_cost", "demand"]].values
    return totals


def daily_cost(records, penalty):
    return 0.35 * records[..., 0] + penalty * records[..., 1] + records[..., 2]


def choose(validation, penalty):
    """Minimize validation cost among quantile targets. Point is a comparator."""
    return 1 + daily_cost(validation[1:], penalty).sum(axis=1).argmin()


def paired_interval(diff):
    # Resample whole weeks jointly across products and policies.
    weeks = diff.reshape(-1, 7).sum(axis=1)
    draws = np.random.default_rng(42).choice(weeks, size=(5000, len(weeks)))
    return np.quantile(draws.sum(axis=1), [.025, .975])


def study(panel):
    rows = []
    for name, model in MODELS.items():
        for lead in (1, 3, 5):
            validation, test = evaluate(panel, model, lead)
            for penalty in (2, 6, 12, 24):
                selected = choose(validation, penalty)
                for policy, i in [("point", 0), ("fixed90", 1 + GRID.index(0.90)), ("selected", selected)]:
                    stock, lost, _, demand = test[i].sum(axis=0)
                    costs = daily_cost(test[i], penalty)
                    diff = costs - daily_cost(test[0], penalty)
                    lo, hi = paired_interval(diff)
                    rows.append(dict(model=name, lead=lead, penalty=penalty, policy=policy,
                                     q=GRID[i-1] if i else np.nan,
                                     validation_cost=daily_cost(validation[i], penalty).sum(),
                                     cost=costs.sum(), fill_pct=100*(1-lost/demand),
                                     mean_stock=stock/DAYS/panel.sku.nunique(),
                                     delta=diff.sum(), low=lo, high=hi))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    results = study(load_csv(Path("retail_daily.csv")))
    results.to_csv("retail_metrics.csv", index=False, float_format="%.4f")
    print(results.query("lead == 3 and penalty == 12").to_string(index=False))
