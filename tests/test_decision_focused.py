import numpy as np
import pytest
import torch

from src.decision_focused import fit, holdout_frame, newsvendor_loss, order_units
from src.features import prepare
from src.two_stage import daily_forecast_units, fit as fit_two_stage

TRAIN = {"max_epochs": 15, "patience": 4, "batch_size": 128, "verbose": False}


@pytest.fixture(scope="module")
def splits(synthetic_sales):
    return prepare(synthetic_sales)


@pytest.fixture(scope="module")
def orders(splits):
    """Order quantities on the synthetic holdout at p = h (median) and p = 19 (95th percentile)."""
    return {p: order_units(fit(splits, p, seed=0, **TRAIN), splits.holdout) for p in (1.0, 19.0)}


def test_loss_matches_the_cost_formula():
    q = torch.tensor([[100.0], [90.0], [0.0]])
    d = torch.tensor([[100.0], [100.0], [50.0]])
    scale = torch.ones(3)
    assert newsvendor_loss(19.0)(q, d, scale).item() == pytest.approx((0 + 190 + 950) / 3)


def test_loss_weights_each_sku_by_its_scale():
    """Scaled units times scale = cost in real units, so a 10x bigger SKU counts 10x."""
    q, d = torch.tensor([[0.0], [0.0]]), torch.tensor([[1.0], [1.0]])
    assert newsvendor_loss(19.0)(q, d, torch.tensor([1.0, 10.0])).item() == pytest.approx(19 * 11 / 2)


def test_equal_costs_track_the_median(orders, splits):
    """At p = h the best order is the median: about half the weeks should be covered."""
    demand = holdout_frame(splits)["demand"].to_numpy()
    coverage = np.mean(demand <= orders[1.0])
    assert 0.2 <= coverage <= 0.8


def test_high_stockout_cost_orders_above_the_mean_forecast(orders, splits):
    forecast = daily_forecast_units(fit_two_stage(splits, seed=0, **TRAIN), splits.holdout).sum(axis=1)
    assert orders[19.0].mean() > forecast.mean()
    assert orders[19.0].mean() > orders[1.0].mean()


def test_high_stockout_cost_covers_most_weeks(orders, splits):
    demand = holdout_frame(splits)["demand"].to_numpy()
    assert np.mean(demand <= orders[19.0]) >= 0.8
