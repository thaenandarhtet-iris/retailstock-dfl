"""
Combine the per-method cost files into the two tables the README reports.

    results/summary.csv      every method at every stockout cost, with cost change vs Prophet + safety stock
    results/sensitivity.csv  total cost and service level by stockout cost, one column per method

Usage (after src.baseline, src.two_stage and src.decision_focused):
    python -m src.results
"""
import pandas as pd

from src.config import RESULTS

METHOD_FILES = {
    "prophet_safety_stock": "baseline_costs.csv",
    "two_stage_safety_stock": "two_stage_costs.csv",
    "decision_focused": "decision_focused_costs.csv",
}
SHORT = {"prophet_safety_stock": "prophet", "two_stage_safety_stock": "two_stage", "decision_focused": "decision_focused"}
BASELINE = "prophet_safety_stock"


def load_method_costs(results_dir=RESULTS) -> pd.DataFrame:
    frames = [pd.read_csv(results_dir / name) for name in METHOD_FILES.values()]
    combined = pd.concat(frames, ignore_index=True)
    return combined[combined["method"].isin(METHOD_FILES)]


def build_summary(costs: pd.DataFrame) -> pd.DataFrame:
    order = {m: i for i, m in enumerate(METHOD_FILES)}
    base = costs[costs["method"] == BASELINE].set_index("stockout_cost")["total_cost"]
    summary = costs.assign(
        cost_vs_prophet_pct=lambda d: (100 * (d["total_cost"] / d["stockout_cost"].map(base) - 1)).round(1),
        _order=lambda d: d["method"].map(order),
    ).sort_values(["stockout_cost", "_order"]).drop(columns=["_order", "decisions"])
    return summary.reset_index(drop=True)


def build_sensitivity(summary: pd.DataFrame) -> pd.DataFrame:
    wide = summary.pivot(index=["stockout_cost", "critical_ratio"], columns="method",
                         values=["total_cost", "service_level", "cost_vs_prophet_pct"])
    columns = {}
    for method, short in SHORT.items():
        columns[f"{short}_cost"] = wide[("total_cost", method)]
        columns[f"{short}_service"] = wide[("service_level", method)]
    for method in ("two_stage_safety_stock", "decision_focused"):
        columns[f"{SHORT[method]}_vs_prophet_pct"] = wide[("cost_vs_prophet_pct", method)]
    return pd.DataFrame(columns).reset_index()


def main():
    summary = build_summary(load_method_costs())
    sensitivity = build_sensitivity(summary)
    summary.to_csv(RESULTS / "summary.csv", index=False)
    sensitivity.to_csv(RESULTS / "sensitivity.csv", index=False)
    print(sensitivity.to_string(index=False))


if __name__ == "__main__":
    main()
