import pandas as pd
import pytest

from src.config import HOLDOUT_START
from src.windows import all_origins, history_before, week_days, week_starts, weekly_demand


def test_holdout_weeks():
    starts = week_starts("holdout")
    assert len(starts) == 12
    assert starts[0] == pd.Timestamp("2017-10-03")
    assert week_days(starts[-1])[-1] == pd.Timestamp("2017-12-25")   # last 6 days of the year are dropped
    assert (starts[1:] - starts[:-1] == pd.Timedelta(days=7)).all()  # back to back, no overlap


def test_validation_weeks_end_before_holdout():
    starts = week_starts("val")
    assert len(starts) == 12
    assert week_days(starts[-1])[-1] == HOLDOUT_START - pd.Timedelta(days=1)
    assert (starts[1:] - starts[:-1] == pd.Timedelta(days=7)).all()


def test_unknown_split():
    with pytest.raises(ValueError):
        week_starts("test")


def test_history_stops_the_day_before_each_origin(synthetic_sales):
    for origin in all_origins():
        seen = history_before(synthetic_sales, origin)
        assert seen["date"].max() == origin - pd.Timedelta(days=1)
        for _, sku in seen.groupby(["store", "item"]):
            assert sku["date"].max() < origin


def test_weekly_demand_sums_seven_days(synthetic_sales):
    starts = week_starts("holdout")
    weekly = weekly_demand(synthetic_sales, starts)
    assert len(weekly) == 4 * 12
    one = synthetic_sales[(synthetic_sales.store == 2) & (synthetic_sales.item == 1)]
    first = one[one.date.isin(week_days(starts[0]))].sales.sum()
    got = weekly[(weekly.store == 2) & (weekly.item == 1) & (weekly.week_start == starts[0])].demand.item()
    assert got == first


def test_weekly_demand_rejects_missing_days(synthetic_sales):
    gap = synthetic_sales[synthetic_sales.date != pd.Timestamp("2017-10-05")]
    with pytest.raises(ValueError, match="missing days"):
        weekly_demand(gap, week_starts("holdout"))
