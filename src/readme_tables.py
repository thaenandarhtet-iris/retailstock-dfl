"""
Render the README's results tables from results/*.csv and write them between their markers in README.md:

    <!-- table:headline -->  ...  <!-- /table:headline -->

so no number in those tables is ever typed by hand. A test fails if README.md and the results files disagree.

Usage:
    python -m src.readme_tables
"""
import re

import pandas as pd

from src.config import RESULTS, ROOT, STOCKOUT_COST

README = ROOT / "README.md"
LABELS = {
    "prophet_safety_stock": "Prophet + safety stock (RetailStock)",
    "two_stage_safety_stock": "PyTorch forecast + safety stock",
    "decision_focused": "PyTorch trained on the cost (decision-focused)",
}


def _pct(value: float) -> str:
    return "baseline" if value == 0 else f"{value:+.1f}%".replace("-", "−")


def _markdown(header: list[str], rows: list[list[str]], align: str) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def headline(summary: pd.DataFrame) -> str:
    at = summary[summary["stockout_cost"] == STOCKOUT_COST]
    best = at["total_cost"].min()
    rows = []
    for method, label in LABELS.items():
        r = at[at["method"] == method].iloc[0]
        cost = f"{r.total_cost:,.0f}"
        rows.append([label, f"**{cost}**" if r.total_cost == best else cost, _pct(r.cost_vs_prophet_pct),
                     f"{r.service_level:.1%}", f"{r.units_left_over:,.0f}", f"{r.units_short:,.0f}"])
    return _markdown(["Method", "Total cost", "vs Prophet", "Service level", "Units left over", "Units short"],
                     rows, ["---", "---:", "---:", "---:", "---:", "---:"])


def sensitivity(table: pd.DataFrame) -> str:
    rows = []
    for _, r in table.iterrows():
        costs = {k: r[f"{k}_cost"] for k in ("prophet", "two_stage", "decision_focused")}
        best = min(costs.values())

        def cell(key, pct=None):
            text = f"{costs[key]:,.0f}" + (f" ({_pct(pct)})" if pct is not None else "")
            return f"**{text}**" if costs[key] == best else text

        rows.append([f"{r.stockout_cost:g}", f"{r.critical_ratio:.2f}", cell("prophet"),
                     cell("two_stage", r.two_stage_vs_prophet_pct),
                     cell("decision_focused", r.decision_focused_vs_prophet_pct)])
    return _markdown(["Stockout cost p", "Target service p/(p+1)", "Prophet + SS", "PyTorch + SS",
                      "Decision-focused"], rows, ["---:", "---:", "---:", "---:", "---:"])


def forecast_accuracy(summary: pd.DataFrame) -> str:
    rows = []
    for method in ("prophet_safety_stock", "two_stage_safety_stock"):
        r = summary[summary["method"] == method].iloc[0]
        rows.append([LABELS[method].replace(" + safety stock", "").replace(" (RetailStock)", ""),
                     f"{r.forecast_wape:.1f}%"])
    return _markdown(["Forecast", "Weekly WAPE, 6,000 product-weeks"], rows, ["---", "---:"])


def render() -> dict[str, str]:
    summary = pd.read_csv(RESULTS / "summary.csv")
    return {
        "headline": headline(summary),
        "sensitivity": sensitivity(pd.read_csv(RESULTS / "sensitivity.csv")),
        "forecast": forecast_accuracy(summary),
    }


def _pattern(name: str) -> re.Pattern:
    return re.compile(rf"(<!-- table:{name} -->\n).*?(\n<!-- /table:{name} -->)", re.DOTALL)


def current(readme: str) -> dict[str, str]:
    found = {}
    for name in render():
        match = _pattern(name).search(readme)
        if match is None:
            raise ValueError(f"README.md has no <!-- table:{name} --> block")
        found[name] = readme[match.end(1):match.start(2)]
    return found


def fill(readme: str, tables: dict[str, str]) -> str:
    for name, table in tables.items():
        readme, count = _pattern(name).subn(lambda m, t=table: m.group(1) + t + m.group(2), readme)
        if count != 1:
            raise ValueError(f"README.md needs exactly one <!-- table:{name} --> block, found {count}")
    return readme


def main():
    README.write_text(fill(README.read_text(), render()))
    print(f"updated {len(render())} tables in README.md")


if __name__ == "__main__":
    main()
