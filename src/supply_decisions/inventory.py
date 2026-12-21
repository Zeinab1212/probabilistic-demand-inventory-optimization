"""Periodic-review, deterministic-lead-time, lost-sales inventory simulator."""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class InventoryConfig:
    lead_time: int = 3
    holding_cost: float = 0.35
    lost_sale_cost: float = 12.0
    order_cost: float = 3.0

    def __post_init__(self) -> None:
        if self.lead_time < 1 or min(self.holding_cost, self.lost_sale_cost, self.order_cost) < 0:
            raise ValueError("Lead time must be positive and costs nonnegative.")


def simulate(
    demand: np.ndarray,
    targets: np.ndarray,
    initial_stock: int,
    config: InventoryConfig,
) -> pd.DataFrame:
    """Order at start of day after receipts, then observe and fulfill demand.

    Targets represent order-up-to inventory positions, not order quantities.
    Demand exceeding on-hand stock is lost; there are no backorders.
    """
    demand = np.asarray(demand, dtype=float)
    targets = np.asarray(targets, dtype=float)
    if demand.ndim != 1 or targets.shape != demand.shape or len(demand) == 0:
        raise ValueError("Demand and target must be equal-length nonempty vectors.")
    if not np.isfinite(demand).all() or not np.isfinite(targets).all():
        raise ValueError("Demand and targets must be finite.")
    if (demand < 0).any() or (targets < 0).any() or initial_stock < 0:
        raise ValueError("Stock, demand and targets must be nonnegative.")
    if not np.allclose(demand, np.round(demand)):
        raise ValueError("Demand must be integer-valued.")
    on_hand = int(initial_stock)
    pipeline: list[tuple[int, int]] = []
    records = []
    for day, (d, target) in enumerate(zip(demand.astype(int), targets)):
        received = 0
        while pipeline and pipeline[0][0] <= day:
            _, qty = heapq.heappop(pipeline)
            received += qty
        on_hand += received
        position = on_hand + sum(qty for _, qty in pipeline)
        order = max(0, math.ceil(target) - position)
        if order:
            heapq.heappush(pipeline, (day + config.lead_time, order))
        sales = min(int(d), on_hand)
        lost = int(d) - sales
        on_hand -= sales
        holding = on_hand * config.holding_cost
        shortage = lost * config.lost_sale_cost
        ordering = config.order_cost if order else 0.0
        records.append({
            "day": day, "demand": int(d), "sales": sales, "lost_sales": lost,
            "order": order, "received": received, "on_hand": on_hand,
            "pipeline": sum(qty for _, qty in pipeline), "target": float(target),
            "holding_cost": holding, "lost_sale_cost": shortage,
            "ordering_cost": ordering, "total_cost": holding + shortage + ordering,
        })
    return pd.DataFrame.from_records(records)


def summarize(records: pd.DataFrame) -> dict[str, float]:
    total_demand = float(records["demand"].sum())
    return {
        "total_cost": float(records["total_cost"].sum()),
        "holding_cost": float(records["holding_cost"].sum()),
        "lost_sale_cost": float(records["lost_sale_cost"].sum()),
        "ordering_cost": float(records["ordering_cost"].sum()),
        "fill_rate": float(records["sales"].sum() / total_demand) if total_demand else 1.0,
        "lost_units": int(records["lost_sales"].sum()),
        "avg_on_hand": float(records["on_hand"].mean()),
    }
