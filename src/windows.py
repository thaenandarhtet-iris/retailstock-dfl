"""
Weekly decision windows and the rolling-origin rule.

Every decision is an order placed on the morning of a week start, covering that day and the next 6.
The order may use sales up to and including the day before the week start, never later.
"""
import pandas as pd

from src.config import HOLDOUT_START, HOLDOUT_WEEKS, HORIZON, VAL_START, VAL_WEEKS


def week_starts(split: str) -> pd.DatetimeIndex:
    """'val': the 12 weeks before the holdout. 'holdout': the 12 scored weeks from 2017-10-03."""
    if split == "val":
        return pd.date_range(VAL_START, periods=VAL_WEEKS, freq="7D")
    if split == "holdout":
        return pd.date_range(HOLDOUT_START, periods=HOLDOUT_WEEKS, freq="7D")
    raise ValueError(f"unknown split {split!r}; use 'val' or 'holdout'")


def all_origins() -> pd.DatetimeIndex:
    return week_starts("val").append(week_starts("holdout"))


def history_before(frame: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Rows a decision made on `origin` is allowed to see: strictly before it."""
    return frame[frame["date"] < origin]


def week_days(origin: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(origin, periods=HORIZON, freq="D")


def weekly_demand(sales: pd.DataFrame, starts: pd.DatetimeIndex) -> pd.DataFrame:
    """Total sales per SKU over each 7-day window. Columns: store, item, week_start, demand."""
    parts = []
    for start in starts:
        days = sales[sales["date"].isin(week_days(start))]
        week = days.groupby(["store", "item"])["sales"].agg(["sum", "count"]).reset_index()
        if (week["count"] != HORIZON).any():
            raise ValueError(f"week starting {start.date()} is missing days for some SKUs")
        parts.append(week.assign(week_start=start).rename(columns={"sum": "demand"}).drop(columns="count"))
    return pd.concat(parts, ignore_index=True)[["store", "item", "week_start", "demand"]]
