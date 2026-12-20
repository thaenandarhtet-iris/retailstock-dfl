import numpy as np
import pandas as pd
import pytest
import torch

from src.config import HOLDOUT_START, VAL_START
from src.features import N_LAGS, build_examples, sales_matrix, sku_scale, target_months, training_origins
from src.windows import week_starts, weekly_demand


@pytest.fixture(scope="module")
def matrix(synthetic_sales):
    return sales_matrix(synthetic_sales)


def test_matrix_shape(matrix):
    assert matrix.values.shape == (4, len(pd.date_range("2016-01-01", "2017-12-31")))


def test_matrix_rejects_gaps(synthetic_sales):
    with pytest.raises(ValueError):
        sales_matrix(synthetic_sales[synthetic_sales.date != pd.Timestamp("2017-03-01")])


def test_scale_uses_only_days_before_validation(synthetic_sales, matrix):
    altered = synthetic_sales.copy()
    altered.loc[altered.date >= VAL_START, "sales"] = 10_000
    np.testing.assert_array_equal(sku_scale(matrix), sku_scale(sales_matrix(altered)))


def test_training_targets_end_before_validation(matrix):
    origins = training_origins(matrix)
    assert (origins + pd.Timedelta(days=6)).max() < VAL_START
    assert origins.min() == matrix.dates[N_LAGS]


def test_lags_are_the_56_days_before_the_origin(matrix):
    scale = sku_scale(matrix)
    origin = week_starts("holdout")[3]
    ex = build_examples(matrix, pd.DatetimeIndex([origin]), scale)
    t = matrix.dates.get_loc(origin)
    np.testing.assert_allclose(ex.lags[2].numpy() * scale[2], matrix.values[2, t - N_LAGS:t], rtol=1e-6)
    np.testing.assert_allclose(ex.target[2].numpy() * scale[2], matrix.values[2, t:t + 7], rtol=1e-6)


def test_inputs_ignore_everything_from_the_origin_on(synthetic_sales, matrix):
    """For each holdout week, scrambling sales on and after its start must leave that week's inputs unchanged."""
    scale = sku_scale(matrix)
    for origin in week_starts("holdout"):
        altered = synthetic_sales.copy()
        altered.loc[altered.date >= origin, "sales"] = 999
        before = build_examples(matrix, pd.DatetimeIndex([origin]), scale)
        after = build_examples(sales_matrix(altered), pd.DatetimeIndex([origin]), scale)
        for a, b in zip(before.inputs(), after.inputs()):
            assert torch.equal(a, b)


def test_holdout_targets_match_weekly_demand(synthetic_sales, matrix):
    starts = week_starts("holdout")
    ex = build_examples(matrix, starts, sku_scale(matrix))
    got = (ex.target.numpy() * ex.scale.numpy()[:, None]).sum(axis=1).round()
    expected = weekly_demand(synthetic_sales, starts).set_index(["store", "item", "week_start"])["demand"]
    keys = pd.MultiIndex.from_frame(ex.keys.rename(columns={"origin": "week_start"}))
    np.testing.assert_array_equal(got, expected.loc[keys].to_numpy())


def test_calendar_and_ids(matrix):
    ex = build_examples(matrix, week_starts("holdout"), sku_scale(matrix))
    assert (ex.dow == HOLDOUT_START.day_of_week).all()          # every holdout week starts on a Tuesday
    assert set(ex.store.tolist()) == {0, 1} and set(ex.item.tolist()) == {0, 1}
    assert ex.month.min() >= 0 and ex.month.max() <= 11


def test_origin_without_enough_history_is_rejected(matrix):
    with pytest.raises(ValueError):
        build_examples(matrix, matrix.dates[:1], sku_scale(matrix))


def test_target_months_follow_the_week_across_a_month_boundary():
    months = target_months(pd.DatetimeIndex([pd.Timestamp("2017-10-31"), pd.Timestamp("2017-12-26")]))
    assert months[0].tolist() == [9, 10, 10, 10, 10, 10, 10]      # Oct 31, then Nov 1-6
    assert months[1].tolist() == [11, 11, 11, 11, 11, 11, 0]      # Dec 26-31, then Jan 1
