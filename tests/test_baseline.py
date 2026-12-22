from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from src.baseline import (PROPHET_DAILY, daily_error_std, holdout_decisions, load_prophet, safety_stock_order,
                          summarize_forecast_method)
from src.config import HOLDOUT_START, STOCKOUT_GRID
from src.windows import all_origins, week_days


def test_safety_stock_formula():
    z = NormalDist().inv_cdf(0.95)
    assert safety_stock_order(100, 10, 19) == pytest.approx(100 + z * 10 * np.sqrt(7))


def test_safety_stock_is_zero_at_equal_costs():
    assert safety_stock_order(100, 10, 1) == pytest.approx(100)


def test_higher_stockout_cost_orders_more():
    orders = [safety_stock_order(100, 10, p) for p in STOCKOUT_GRID]
    assert orders == sorted(orders)


def test_sigma_ignores_the_holdout(synthetic_sales, synthetic_prophet):
    """Changing every holdout sale must not change sigma: it may only come from validation weeks."""
    before = daily_error_std(synthetic_prophet, synthetic_sales)
    altered = synthetic_sales.copy()
    altered.loc[altered.date >= HOLDOUT_START, "sales"] += 1000
    pd.testing.assert_series_equal(before, daily_error_std(synthetic_prophet, altered))


def test_orders_ignore_the_holdout(synthetic_sales, synthetic_prophet):
    """Order quantities must not move when holdout demand changes; only the scored demand column may."""
    base = holdout_decisions(synthetic_sales, synthetic_prophet)
    altered = synthetic_sales.copy()
    altered.loc[altered.date >= HOLDOUT_START, "sales"] *= 3
    moved = holdout_decisions(altered, synthetic_prophet)
    q_cols = [c for c in base.columns if c.startswith("q_")]
    pd.testing.assert_frame_equal(base[q_cols], moved[q_cols])
    assert (moved["demand"] > base["demand"]).all()


def test_decisions_shape(synthetic_sales, synthetic_prophet):
    decisions = holdout_decisions(synthetic_sales, synthetic_prophet)
    assert len(decisions) == 4 * 12
    assert decisions[["forecast", "sigma"]].notna().all().all()


def test_safety_stock_hits_roughly_the_target(synthetic_sales, synthetic_prophet):
    """With a perfect mean forecast and Poisson noise, the 95% rule should land near 95% service."""
    summary = summarize_forecast_method(holdout_decisions(synthetic_sales, synthetic_prophet), "prophet")
    row = summary[(summary.method == "prophet_safety_stock") & (summary.stockout_cost == 19)].iloc[0]
    assert row.service_level >= 0.85


@pytest.mark.skipif(not PROPHET_DAILY.exists(), reason="prophet_daily.csv not generated")
def test_prophet_file_contract():
    frame = load_prophet()
    assert len(frame) == 500 * len(all_origins()) * 7
    assert frame["yhat"].notna().all() and (frame["yhat"] >= 0).all()
    assert set(frame["origin"]) == set(all_origins())
    expected_dates = frame["origin"] + pd.to_timedelta(frame.groupby(["store", "item", "origin"]).cumcount(), unit="D")
    assert (frame["date"] == expected_dates).all()
    assert frame.groupby(["store", "item", "origin"]).size().eq(7).all()
    assert frame["date"].isin(week_days(all_origins()[-1])).sum() == 500 * 7
