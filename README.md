# Demand uncertainty and inventory decisions

A reproducible research portfolio project that links time-series forecasts to inventory replenishment decisions. The central question is whether explicitly accounting for demand uncertainty improves operational outcomes compared with replenishing against a point forecast alone.

This is an AI-assisted portfolio prototype, developed for study and review. All included results are based on simulated demand, not proprietary data or historical business performance.

## Results at a glance

![Simulated cost and fill-rate comparison](results/decision_comparison.png)

In the reproducible demonstration (four simulated SKUs, 56 holdout days, three-day lead time), the calibrated quantile policies serve more demand at lower illustrative cost than their point-forecast counterparts.

| Forecast model | Replenishment target | Total cost (illustrative units) | Unit fill rate | Mean on-hand units |
|---|---|---:|---:|---:|
| SeasonalNaive | Point | 8,325.45 | 82.1% | 11.10 |
| SeasonalNaive | Empirical 90th percentile | 4,996.95 | 93.8% | 25.97 |
| AutoETS | Point | 7,069.00 | 85.1% | 8.66 |
| AutoETS | Empirical 90th percentile | 4,406.25 | 94.6% | 21.50 |

Within this particular experiment, moving from the AutoETS point target to its calibrated quantile target lowers modeled total cost by **37.7%** and increases unit fill rate by **9.5 percentage points**. It also increases average stock on hand. This is a trade-off, not a claim that the policy is universally optimal.

The forecast and inventory metrics are separate: better forecast accuracy does not automatically imply a better replenishment policy.

| Forecast model | Protection-period MAE (units) | 0.90 quantile pinball loss | Empirical upper-quantile coverage |
|---|---:|---:|---:|
| SeasonalNaive | 17.87 | 4.80 | 84.4% |
| AutoETS | 13.18 | 4.10 | 86.8% |

Both coverage values are below the nominal 90% level. This suggests imperfect calibration under intermittent demand and shocks; the quantile targets should not be interpreted as guaranteed service levels.

![Example rolling forecast](results/forecast_example.png)

## Approach

1. **Generate demand:** four discrete SKU demand series with weekly seasonality, trend, random shocks and one intermittent series. Seed 42 and 280 daily observations per SKU are the default. A user-supplied CSV is also supported.
2. **Forecast:** [Nixtla's StatsForecast](https://github.com/Nixtla/statsforecast) supplies the SeasonalNaive benchmark and AutoETS. Each origin fits only observations available before that origin.
3. **Calibrate uncertainty:** retain up to 120 completed, historical multi-step residual vectors. Add each complete residual vector to the current point forecast, clip negative values, and sum over the protection period. The empirical quantile across those scenarios gives a risk-aware demand target. Keeping full residual paths preserves their within-path dependence.
4. **Compare inventory decisions:** daily periodic review, deterministic lead time, and lost sales. Compare each model's summed point forecast against an empirical 0.90 quantile target, with identical initial stock and holdout demand.
5. **Evaluate:** use rolling-origin MAE, pinball loss and interval coverage for forecasting; use holding cost, lost-sales cost, ordering cost, average stock and fill rate for the downstream decision.

### Replenishment policy

With lead time L and a one-day review interval, the protection period is L + 1 days. At each review, receipts scheduled for that day are added to stock. The new order is

```text
inventory_position = on_hand + outstanding_orders
order_quantity = max(0, ceil(target) - inventory_position)
```

The order arrives after L days; the day's demand is then served from stock on hand. Unserved demand is lost rather than backordered.

The targets are heuristics rather than a solved dynamic program. The holding cost is 0.35 per end-of-day unit, lost sales cost 12 per unit, and ordering cost 3 per positive order. Currency units are illustrative. No business costs or demand values were taken from prior employers.

### Leakage controls

- Each point forecast at time t uses only demand before t.
- Calibration paths may enter the residual pool only after their full protection period has been observed; no future holdout observations are used to set a decision.
- Forecast scoring excludes origins that cannot be evaluated against a complete realized protection-period window.
- Every policy faces identical underlying demand and starting stock. Full demand is assumed observable in this simulation, even when sales are lost.

## Run locally

Requires Python 3.10+.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install -e .
python -m unittest discover -s tests -v
supply-decisions --output results
```

AutoETS is fitted at many historical origins; the full run takes longer than the small seasonal baseline. For a faster example:

```bash
supply-decisions --seasonal-only --output results/seasonal
```

Explore the cost-service trade-off by varying the target quantile, lead time and cost assumptions:

```bash
supply-decisions --quantile 0.95 --lead-time 5 --output results/scenario_95
```

### Use external demand data

Supply a CSV with the columns `sku,date,demand` (nonnegative daily integer quantities; one row per SKU and date). Make missing dates explicit before running; the data validator intentionally rejects gaps and duplicate dates. Use actual demand rather than censored sales where possible. Do not include private customer or employer data.

```bash
supply-decisions --csv my_daily_demand.csv --test-days 56 --output results/custom
```

## Repository layout

```text
src/supply_decisions/
  data.py          # reproducible synthetic demand and CSV validation
  forecasting.py   # StatsForecast models, historical residual calibration
  inventory.py     # lead-time replenishment simulator and cost accounting
  experiment.py    # cross-model experiment, outputs and plots
tests/
  test_decisions.py   # regression tests and an end-to-end smoke test
results/
  policy_metrics.csv
  forecast_metrics.csv
  rolling_forecasts.csv
  daily_inventory.csv
  experiment_config.json
  data_source.json
  decision_comparison.png
  forecast_example.png
```

## Limitations and extensions

- Results from synthetic demand cannot establish expected savings on real operations. Validate on a suitably licensed public or independently shareable dataset and on more demand regimes before operational use.
- The model is single-echelon, has deterministic lead times, assumes uncensored demand, and ignores supply capacities, purchase costs, multi-location transfers and terminal pipeline value.
- The 90th percentile is fixed before the holdout rather than tuned on it. It is not necessarily the cost-minimizing target; use a separate validation period for quantile selection and uncertainty estimates.
- Protection-window forecasts overlap, so their errors are not independent. An extension would use time-blocked uncertainty intervals for paired policy cost differences.
- A natural next step is stochastic optimization over the entire inventory trajectory, time-varying lead times, and hierarchical forecasts for multiple locations.

This is an exploratory decision-science project, not a production inventory system.
