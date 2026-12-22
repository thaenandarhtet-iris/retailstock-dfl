import importlib.util
import sys

import numpy as np
import pandas as pd
import pytest

from src.config import ROOT, STOCKOUT_GRID
from src.costs import newsvendor_cost
from src.export_demo import DEMO_DATA, SPACE_DATA, combine


def _decisions(demand_shift=0):
    base = pd.DataFrame({"store": [1, 1], "item": [1, 1], "week_start": ["2017-10-03", "2017-10-10"],
                         "demand": [100.0 + demand_shift, 120.0]})
    return base.assign(**{f"q_p{p:g}": [110.0, 115.0] for p in STOCKOUT_GRID})


def test_combine_puts_every_method_side_by_side():
    out = combine({"prophet": _decisions(), "two_stage": _decisions(), "decision_focused": _decisions()})
    assert len(out) == 2
    assert {"prophet_p19", "two_stage_p19", "decision_focused_p49"} <= set(out.columns)
    assert out["demand"].tolist() == [100, 120]


def test_combine_rejects_disagreeing_demand():
    with pytest.raises(ValueError):
        combine({"prophet": _decisions(), "two_stage": _decisions(demand_shift=1)})


@pytest.fixture(scope="module")
def app():
    pytest.importorskip("gradio")
    if not (DEMO_DATA / "decisions.csv").exists():
        pytest.skip("demo data not exported")
    spec = importlib.util.spec_from_file_location("demo_app", ROOT / "demo" / "app.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["demo_app"] = module
    spec.loader.exec_module(module)
    return module


def test_demo_cost_matches_the_scored_cost(app):
    q, d = np.array([0, 90, 100, 130]), np.array([50, 100, 100, 100])
    for p in STOCKOUT_GRID:
        np.testing.assert_allclose(app.newsvendor_cost(q, d, p), newsvendor_cost(q, d, p))


def test_demo_data_adds_up_to_the_results_table(app):
    """Summing the demo's own costs over all 500 products must reproduce results/sensitivity.csv (to rounding)."""
    for p in STOCKOUT_GRID:
        row = app.sensitivity[app.sensitivity.stockout_cost == p].iloc[0]
        for method in app.METHODS:
            total = app.newsvendor_cost(app.decisions[f"{method}_p{p:g}"], app.decisions["demand"], p).sum()
            assert total == pytest.approx(row[f"{method}_cost"], rel=2e-4)


def test_sku_view_returns_three_rows(app):
    _, _, table = app.sku_view(3, 12, 19)
    assert len(table) == 3


@pytest.mark.skipif(not (SPACE_DATA / "decisions.csv").exists(), reason="demo data not exported")
def test_static_space_reads_the_same_data_as_the_gradio_app():
    for name in ("decisions.csv", "sensitivity.csv"):
        assert (SPACE_DATA / name).read_bytes() == (DEMO_DATA / name).read_bytes()
