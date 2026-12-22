import pandas as pd
import pytest

from src.config import RESULTS
from src.results import METHOD_FILES, build_sensitivity, build_summary, load_method_costs


def _costs():
    rows = []
    for p, base in ((4.0, 200.0), (19.0, 300.0)):
        for method, factor in (("prophet_safety_stock", 1.0), ("two_stage_safety_stock", 0.9),
                               ("decision_focused", 0.8)):
            rows.append({"method": method, "stockout_cost": p, "critical_ratio": p / (p + 1),
                         "total_cost": base * factor, "service_level": 0.9, "units_ordered": 1.0,
                         "units_left_over": 1.0, "units_short": 1.0, "decisions": 10, "forecast_wape": 5.0})
    return pd.DataFrame(rows)


def test_cost_change_is_relative_to_prophet_at_the_same_stockout_cost():
    summary = build_summary(_costs())
    got = summary.set_index(["stockout_cost", "method"])["cost_vs_prophet_pct"]
    assert got[(19.0, "prophet_safety_stock")] == 0
    assert got[(19.0, "two_stage_safety_stock")] == pytest.approx(-10)
    assert got[(4.0, "decision_focused")] == pytest.approx(-20)
    assert list(summary["method"][:3]) == list(METHOD_FILES)


def test_sensitivity_has_one_row_per_stockout_cost():
    table = build_sensitivity(build_summary(_costs()))
    assert list(table["stockout_cost"]) == [4.0, 19.0]
    assert table.loc[1, "decision_focused_cost"] == pytest.approx(240)
    assert table.loc[1, "decision_focused_vs_prophet_pct"] == pytest.approx(-20)


@pytest.mark.skipif(not all((RESULTS / f).exists() for f in [*METHOD_FILES.values(), "summary.csv"]),
                    reason="method result files not generated")
def test_committed_summary_regenerates_byte_for_byte(tmp_path):
    out = tmp_path / "summary.csv"
    build_summary(load_method_costs()).to_csv(out, index=False)
    assert out.read_bytes() == (RESULTS / "summary.csv").read_bytes()
