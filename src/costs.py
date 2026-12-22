"""The newsvendor cost every method is scored on, and the summary columns of the results tables."""
import numpy as np
import pandas as pd

from src.config import HOLDING_COST


def newsvendor_cost(q, demand, stockout_cost: float, holding_cost: float = HOLDING_COST) -> np.ndarray:
    """Per-decision cost: holding_cost per leftover unit plus stockout_cost per unit short."""
    q, demand = np.asarray(q, dtype=float), np.asarray(demand, dtype=float)
    return holding_cost * np.maximum(q - demand, 0) + stockout_cost * np.maximum(demand - q, 0)


def critical_ratio(stockout_cost: float, holding_cost: float = HOLDING_COST) -> float:
    return stockout_cost / (stockout_cost + holding_cost)


def summarize(q, demand, stockout_cost: float, holding_cost: float = HOLDING_COST) -> dict:
    """One results-table row for a set of decisions."""
    q, demand = np.asarray(q, dtype=float), np.asarray(demand, dtype=float)
    return {
        "total_cost": float(newsvendor_cost(q, demand, stockout_cost, holding_cost).sum()),
        "service_level": float(np.mean(demand <= q)),
        "units_ordered": float(q.sum()),
        "units_left_over": float(np.maximum(q - demand, 0).sum()),
        "units_short": float(np.maximum(demand - q, 0).sum()),
        "decisions": int(len(q)),
    }


def summary_frame(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    money = ["total_cost", "units_ordered", "units_left_over", "units_short"]
    frame[money] = frame[money].round(1)
    frame["service_level"] = frame["service_level"].round(4)
    return frame
