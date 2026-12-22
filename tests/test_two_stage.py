import numpy as np
import pandas as pd
import pytest

from src.config import STOCKOUT_GRID
from src.features import prepare
from src.two_stage import decisions, fit

FAST = {"max_epochs": 3, "patience": 2, "batch_size": 256, "verbose": False}


@pytest.fixture(scope="module")
def splits(synthetic_sales):
    return prepare(synthetic_sales)


@pytest.fixture(scope="module")
def trained(splits):
    return fit(splits, seed=0, **FAST)


def test_split_sizes(splits):
    assert len(splits.val) == 4 * 12 and len(splits.holdout) == 4 * 12
    assert splits.train.keys["origin"].max() + pd.Timedelta(days=6) < splits.val.keys["origin"].min()


def test_decisions_shape_and_order(trained, splits):
    frame = decisions(trained, splits)
    assert len(frame) == 4 * 12
    assert frame[["forecast", "sigma"]].notna().all().all()
    assert (frame["forecast"] >= 0).all()
    orders = frame[[f"q_p{p:g}" for p in STOCKOUT_GRID]].to_numpy()
    assert (np.diff(orders, axis=1) >= 0).all()                 # higher stockout cost never orders less


def test_same_seed_same_result(splits, trained):
    again = fit(splits, seed=0, **FAST)
    pd.testing.assert_frame_equal(decisions(trained, splits), decisions(again, splits))


def test_model_learns_something(trained, splits):
    """Even 3 epochs on synthetic data should beat forecasting zero by a wide margin."""
    frame = decisions(trained, splits)
    wape = np.abs(frame.demand - frame.forecast).sum() / frame.demand.sum()
    assert wape < 0.5
