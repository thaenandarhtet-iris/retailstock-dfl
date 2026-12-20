"""
Method 1: Prophet + safety stock, scored on the 12 holdout weeks.

    q = Prophet's 7-day forecast + z * sigma * sqrt(7)

z is the standard normal quantile at the critical ratio p / (p + h). sigma is the standard deviation of Prophet's
daily errors over the 12 validation weeks (never the holdout), using the same rolling-origin forecasts.

Usage:
    python -m src.baseline
"""
from statistics import NormalDist

import numpy as np
import pandas as pd

from src.config import HORIZON, PROCESSED, RESULTS, STOCKOUT_GRID
from src.costs import critical_ratio, summarize, summary_frame
from src.data import load_sales
from src.windows import week_starts, weekly_demand

PROPHET_DAILY = PROCESSED / "prophet_daily.csv"
KEYS = ["store", "item"]


def load_prophet(path=PROPHET_DAILY) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/prophet_weekly.py first (see its docstring)")
    return pd.read_csv(path, parse_dates=["origin", "date"])


def daily_error_std(prophet_daily: pd.DataFrame, sales: pd.DataFrame) -> pd.Series:
    """Per-SKU std of (actual - forecast) over the validation weeks only."""
    val = prophet_daily[prophet_daily["origin"].isin(week_starts("val"))]
    joined = val.merge(sales, on=KEYS + ["date"], how="left", validate="one_to_one")
    if joined["sales"].isna().any():
        raise ValueError("Prophet forecasts cover days that have no actual sales")
    return (joined["sales"] - joined["yhat"]).groupby([joined["store"], joined["item"]]).std().rename("sigma")


def weekly_forecast(prophet_daily: pd.DataFrame, split: str) -> pd.DataFrame:
    rows = prophet_daily[prophet_daily["origin"].isin(week_starts(split))]
    weekly = rows.groupby(KEYS + ["origin"])["yhat"].sum().rename("forecast").reset_index()
    return weekly.rename(columns={"origin": "week_start"})


def safety_stock_order(forecast, sigma, stockout_cost: float) -> np.ndarray:
    z = NormalDist().inv_cdf(critical_ratio(stockout_cost))
    return np.asarray(forecast, dtype=float) + z * np.asarray(sigma, dtype=float) * np.sqrt(HORIZON)


def holdout_decisions(sales: pd.DataFrame, prophet_daily: pd.DataFrame) -> pd.DataFrame:
    """One row per SKU-week: actual demand, Prophet forecast, sigma, and the order quantity for each stockout cost."""
    demand = weekly_demand(sales, week_starts("holdout"))
    frame = demand.merge(weekly_forecast(prophet_daily, "holdout"), on=KEYS + ["week_start"], how="left",
                         validate="one_to_one")
    frame = frame.merge(daily_error_std(prophet_daily, sales).reset_index(), on=KEYS, how="left")
    if frame[["forecast", "sigma"]].isna().any().any():
        raise ValueError("missing Prophet forecasts for some holdout SKU-weeks")
    for p in STOCKOUT_GRID:
        frame[f"q_p{p:g}"] = safety_stock_order(frame["forecast"], frame["sigma"], p)
    return frame


def wape(actual, forecast) -> float:
    actual, forecast = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    return float(100 * np.abs(actual - forecast).sum() / actual.sum())


def summarize_forecast_method(decisions: pd.DataFrame, name: str) -> pd.DataFrame:
    """Results rows for a forecast-then-safety-stock method, with and without the safety stock.

    `decisions` needs columns demand, forecast and q_p{p} for every stockout cost in STOCKOUT_GRID.
    """
    rows = []
    forecast_wape = round(wape(decisions["demand"], decisions["forecast"]), 2)
    for p in STOCKOUT_GRID:
        for method, q in ((f"{name}_safety_stock", decisions[f"q_p{p:g}"]),
                          (f"{name}_no_safety_stock", decisions["forecast"])):
            rows.append({"method": method, "stockout_cost": p, "critical_ratio": round(critical_ratio(p), 4),
                         **summarize(q, decisions["demand"], p), "forecast_wape": forecast_wape})
    return summary_frame(rows)


def main():
    sales = load_sales()
    decisions = holdout_decisions(sales, load_prophet())
    summary = summarize_forecast_method(decisions, "prophet")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    decisions.round({c: 4 for c in decisions.select_dtypes("number").columns}).to_csv(PROCESSED / "decisions_baseline.csv", index=False)
    summary.to_csv(RESULTS / "baseline_costs.csv", index=False)

    print(f"{decisions[KEYS].drop_duplicates().shape[0]} SKUs x {decisions.week_start.nunique()} holdout weeks "
          f"= {len(decisions)} decisions; weekly forecast WAPE {summary.forecast_wape.iloc[0]:.1f}%")
    print(summary.drop(columns=["forecast_wape", "decisions"]).to_string(index=False))


if __name__ == "__main__":
    main()
