"""A small synthetic dataset in the shape of Kaggle's train.csv, so tests never need the real file."""
import numpy as np
import pandas as pd
import pytest

from src.windows import all_origins, week_days


def _expected(store: int, item: int, dates: pd.DatetimeIndex) -> np.ndarray:
    weekday = np.array([0.8, 0.9, 0.95, 1.0, 1.1, 1.25, 1.3])[dates.day_of_week]
    return 10 * store + 5 * item + 8 * weekday


@pytest.fixture(scope="session")
def synthetic_sales() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.date_range("2016-01-01", "2017-12-31", freq="D")
    parts = [
        pd.DataFrame({"date": dates, "store": store, "item": item,
                      "sales": rng.poisson(_expected(store, item, dates))})
        for store in (1, 2) for item in (1, 2)
    ]
    return pd.concat(parts, ignore_index=True)


@pytest.fixture(scope="session")
def synthetic_prophet() -> pd.DataFrame:
    """Stand-in for prophet_daily.csv: forecasts equal to the true expected demand."""
    parts = []
    for store in (1, 2):
        for item in (1, 2):
            for origin in all_origins():
                days = week_days(origin)
                parts.append(pd.DataFrame({"store": store, "item": item, "origin": origin, "date": days,
                                           "yhat": _expected(store, item, days)}))
    return pd.concat(parts, ignore_index=True)
