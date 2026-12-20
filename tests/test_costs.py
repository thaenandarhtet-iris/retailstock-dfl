import numpy as np
import pytest

from src.costs import critical_ratio, newsvendor_cost, summarize


@pytest.mark.parametrize(
    "q, demand, p, expected",
    [
        (100, 100, 19, 0),        # exact: no cost
        (0, 50, 19, 950),         # order nothing: every unit short
        (120, 100, 19, 20),       # 20 left over at h = 1
        (90, 100, 19, 190),       # 10 short at p = 19
        (90, 100, 4, 40),
        (0, 0, 19, 0),
    ],
)
def test_cost_matches_hand_values(q, demand, p, expected):
    assert newsvendor_cost(q, demand, p) == pytest.approx(expected)


def test_cost_is_vectorized():
    q = np.array([100, 0, 120, 90])
    d = np.array([100, 50, 100, 100])
    np.testing.assert_allclose(newsvendor_cost(q, d, 19), [0, 950, 20, 190])


def test_holding_cost_is_used():
    assert newsvendor_cost(110, 100, 19, holding_cost=2.5) == pytest.approx(25)


def test_critical_ratio():
    assert critical_ratio(19) == pytest.approx(0.95)
    assert critical_ratio(1) == pytest.approx(0.5)


def test_summary_counts_service_and_units():
    row = summarize([100, 0, 120, 90], [100, 50, 100, 100], 19)
    assert row["total_cost"] == pytest.approx(1160)
    assert row["service_level"] == pytest.approx(0.5)      # q >= D in weeks 1 and 3
    assert row["units_left_over"] == pytest.approx(20)
    assert row["units_short"] == pytest.approx(60)
    assert row["decisions"] == 4
