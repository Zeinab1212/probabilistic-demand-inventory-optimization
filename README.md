# When is extra inventory worth the cost?

A retailer can fill more orders by carrying extra stock. How expensive must a missed sale be before that buffer pays for itself?

Using **20 products from UCI Online Retail**, I compare a point target, a fixed 90th percentile and a percentile chosen on earlier sales. The sales observations are real. Replenishment, shortages and costs are simulated. This is an AI-assisted learning project. AI generated the implementation and helped with the analysis.

![Percentage change in cost as the lost-sale penalty increases](retail_cost.png)

*Weekly seasonal naïve forecast, three-day delivery, 56 test days. Below zero means lower simulated cost than ordering up to the point forecast.*

## What changed the decision?

For the weekly baseline, a fixed 90th percentile cost **50.9% more** than the point target when each lost unit cost 2. At a penalty of 12, the same policy cost **32.1% less**. The increase in stock was substantial.

| Target at penalty 12 | Cost units | Units served | Mean stock per SKU |
|---|---:|---:|---:|
| Point | 307,235 | 68.5% | 101.7 |
| Fixed 90th percentile | 208,663 | 88.8% | 285.4 |
| Validation choice, 75th percentile | 233,742 | 80.5% | 170.9 |

The 75th percentile narrowly beat the 90th in validation (172,311 vs 174,066), then lost by 25,079 in testing. A single validation window gave a fragile choice. Repeated seasonal splits would help assess stability.

## Experimental design

- **Sales panel.** [Chen, D. (2015). Online Retail. UCI](https://doi.org/10.24432/C5BW33), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [derived panel](retail_daily.csv) aggregates paid, positive quantities on six-digit invoices across countries, retaining five-digit numeric product codes. Exclude the last partial day. Fill missing sales days with zero. No customer fields are included.
- **Split.** From 1 December 2010 through 18 August 2011, select the 20 products with the most positive sales days. Validate 19 August–13 October 2011. Test 14 October–8 December 2011. This favors active products. Recorded sales may understate demand during stockouts.
- **Forecast.** StatsForecast weekly seasonal naïve and trailing 7- and 28-day means. Update each day using prior sales. Add the latest 120 completed forecast error paths to the current path, clip negatives at zero and sum over delivery time plus one review day.
- **Decision.** For each model and cost scenario, minimize total validation cost over a common percentile for all products (50, 75, 90, 95 or 98). Freeze it for testing. This is a finite policy search. It does not solve a multistage stochastic program.
- **Simulation.** Compare delivery times of 1, 3 and 5 days and lost-unit penalties of 2, 6, 12 and 24. Charge 0.35 per unit held overnight and 3 per order. Reset each period to the preceding 28-day average times the protection period, rounded up, with no open orders. Ignore terminal pipeline value. The full sales stream stays observable.
- **Uncertainty.** [108 comparisons](retail_metrics.csv) include test cost differences vs the corresponding point policy and 95% percentile intervals from 5,000 paired resamples of eight complete weeks. Resampling keeps the products together. With only eight weeks and possible seasonal drift these intervals are exploratory and conditional on the fitted policies.

## Reproduce the retail study

Use Python 3.11 from the repository root. The panel is included. To rebuild it separately, install openpyxl 3.1.5, download the [UCI archive](https://archive.ics.uci.edu/static/public/352/online+retail.zip) and run `python prepare_retail.py path/to/retail.zip`.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python -m unittest test_retail -v
python retail_study.py
python plot_retail.py
```

[Policy search](retail_study.py) · [Inventory simulator](src/supply_decisions/inventory.py) · [Panel creation](prepare_retail.py)

---

## Companion experiment on synthetic demand

The following example isolates forecast calibration under controlled conditions. It uses a separate simulated dataset and includes AutoETS.

### Results at a glance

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

### Approach

1. **Generate demand:** four discrete SKU demand series with weekly seasonality, trend, random shocks and one intermittent series. Seed 42 and 280 daily observations per SKU are the default. A user-supplied CSV is also supported.
2. **Forecast:** [Nixtla's StatsForecast](https://github.com/Nixtla/statsforecast) supplies the SeasonalNaive benchmark and AutoETS. Each origin fits only observations available before that origin.
3. **Calibrate uncertainty:** retain up to 120 completed, historical multi-step residual vectors. Add each complete residual vector to the current point forecast, clip negative values, and sum over the protection period. The empirical quantile across those scenarios gives a risk-aware demand target. Keeping full residual paths preserves their within-path dependence.
4. **Compare inventory decisions:** daily periodic review, deterministic lead time, and lost sales. Compare each model's summed point forecast against an empirical 0.90 quantile target, with identical initial stock and holdout demand.
5. **Evaluate:** use rolling-origin MAE, pinball loss and interval coverage for forecasting; use holding cost, lost-sales cost, ordering cost, average stock and fill rate for the downstream decision.

#### Replenishment policy

With lead time L and a one-day review interval, the protection period is L + 1 days. At each review, receipts scheduled for that day are added to stock. The new order is

```text
inventory_position = on_hand + outstanding_orders
order_quantity = max(0, ceil(target) - inventory_position)
```

The order arrives after L days; the day's demand is then served from stock on hand. Unserved demand is lost rather than backordered.

The targets are heuristics rather than a solved dynamic program. The holding cost is 0.35 per end-of-day unit, lost sales cost 12 per unit, and ordering cost 3 per positive order. Currency units are illustrative. No business costs or demand values were taken from prior employers.

#### Leakage controls

- Each point forecast at time t uses only demand before t.
- Calibration paths may enter the residual pool only after their full protection period has been observed; no future holdout observations are used to set a decision.
- Forecast scoring excludes origins that cannot be evaluated against a complete realized protection-period window.
- Every policy faces identical underlying demand and starting stock. Full demand is assumed observable in this simulation, even when sales are lost.

### Run locally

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

### Synthetic experiment files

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

### Limitations and extensions

- Results from synthetic demand cannot establish expected savings on real operations. Validate on a suitably licensed public or independently shareable dataset and on more demand regimes before operational use.
- The model is single-echelon, has deterministic lead times, assumes uncensored demand, and ignores supply capacities, purchase costs, multi-location transfers and terminal pipeline value.
- The 90th percentile is fixed before the holdout rather than tuned on it. It is not necessarily the cost-minimizing target; use a separate validation period for quantile selection and uncertainty estimates.
- Protection-window forecasts overlap, so their errors are not independent. An extension would use time-blocked uncertainty intervals for paired policy cost differences.
- A natural next step is stochastic optimization over the entire inventory trajectory, time-varying lead times, and hierarchical forecasts for multiple locations.

This is an exploratory decision-science project, not a production inventory system.
