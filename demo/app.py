"""
Interactive demo for retailstock-dfl: pick a store, an item and a stockout cost, and compare three ways of choosing
the weekly order quantity against what customers actually bought in the 12 holdout weeks (Oct 3 to Dec 25, 2017).

Reads precomputed orders from data/decisions.csv, so it starts in seconds on a free CPU Space.
"""
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
HOLDING_COST = 1.0
STOCKOUT_COSTS = [4, 9, 19, 49]
METHODS = {
    "prophet": ("Prophet + safety stock", "#7f8c9a"),
    "two_stage": ("PyTorch forecast + safety stock", "#e07b39"),
    "decision_focused": ("PyTorch trained on cost", "#2a9d8f"),
}
REPO = "https://github.com/thaenandarhtet-iris/retailstock-dfl"

decisions = pd.read_csv(DATA / "decisions.csv", parse_dates=["week_start"])
sensitivity = pd.read_csv(DATA / "sensitivity.csv")


def newsvendor_cost(q, demand, stockout_cost, holding_cost=HOLDING_COST):
    q, demand = np.asarray(q, dtype=float), np.asarray(demand, dtype=float)
    return holding_cost * np.maximum(q - demand, 0) + stockout_cost * np.maximum(demand - q, 0)


def sku_view(store: int, item: int, stockout_cost: int):
    sku = decisions[(decisions.store == int(store)) & (decisions.item == int(item))].sort_values("week_start")
    weeks, demand = sku["week_start"], sku["demand"].to_numpy()

    orders_fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(weeks, demand, color="black", linewidth=2.2, marker="o", label="Actual demand")
    for method, (label, color) in METHODS.items():
        ax.plot(weeks, sku[f"{method}_p{stockout_cost}"], color=color, linewidth=1.6, marker=".", label=label)
    ax.set_ylabel("units for the week")
    ax.set_title(f"Store {store}, item {item}: weekly order vs demand (stockout cost {stockout_cost})")
    ax.legend(fontsize=8, frameon=False, ncol=2)
    ax.grid(alpha=0.25)
    orders_fig.autofmt_xdate()
    orders_fig.tight_layout()

    cost_fig, ax = plt.subplots(figsize=(9, 3.2))
    rows = []
    for method, (label, color) in METHODS.items():
        q = sku[f"{method}_p{stockout_cost}"].to_numpy()
        cost = newsvendor_cost(q, demand, stockout_cost)
        ax.plot(weeks, np.cumsum(cost), color=color, linewidth=1.8, label=label)
        rows.append({
            "Method": label,
            "Total cost": round(float(cost.sum()), 1),
            "Weeks fully stocked": f"{int((demand <= q).sum())} of {len(q)}",
            "Units left over": round(float(np.maximum(q - demand, 0).sum()), 1),
            "Units short": round(float(np.maximum(demand - q, 0).sum()), 1),
        })
    ax.set_ylabel("running cost")
    ax.set_title("Cost so far: 1 per leftover unit, stockout cost per unit short")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    cost_fig.autofmt_xdate()
    cost_fig.tight_layout()
    plt.close("all")
    return orders_fig, cost_fig, pd.DataFrame(rows)


def overall_table(stockout_cost: int) -> pd.DataFrame:
    row = sensitivity[sensitivity.stockout_cost == stockout_cost].iloc[0]
    out = []
    for method, (label, _) in METHODS.items():
        change = "baseline" if method == "prophet" else f"{row[f'{method}_vs_prophet_pct']:+.1f}%"
        out.append({"Method": label, "Total cost, 500 products": f"{row[f'{method}_cost']:,.0f}",
                    "vs Prophet": change, "Service level": f"{row[f'{method}_service']:.1%}"})
    return pd.DataFrame(out)


INTRO = f"""
# How much stock should a store order each week?

Three methods choose a weekly order for each of 500 store-item products, and each is charged for its mistakes:
**1 per unit left over** at the end of the week and the **stockout cost** (slider) for every unit a customer wanted
but could not buy. Higher stockout costs push every method to hold more.

- **Prophet + safety stock**: a classic forecast plus a buffer sized from past forecast errors.
- **PyTorch forecast + safety stock**: one neural network for all 500 products, same buffer rule.
- **PyTorch trained on cost**: the same network, trained directly on the cost above, so it outputs the order itself.

Holdout: 12 weeks, Oct 3 to Dec 25, 2017. Each order only uses sales from before its week. Code and method: [{REPO}]({REPO})
"""

FOOTER = """
Data: weekly totals derived from Kaggle's
[Store Item Demand Forecasting Challenge](https://www.kaggle.com/competitions/demand-forecasting-kernels-only).
The raw daily data is not included. Costs assume each week stands alone (leftovers do not carry over).
"""

with gr.Blocks(title="Weekly stocking decisions") as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        store = gr.Dropdown(choices=list(range(1, 11)), value=1, label="Store")
        item = gr.Dropdown(choices=list(range(1, 51)), value=1, label="Item")
        stockout = gr.Radio(choices=STOCKOUT_COSTS, value=19, label="Stockout cost per unit short (holding cost = 1)")
    orders_plot = gr.Plot(label="Orders vs demand")
    cost_plot = gr.Plot(label="Running cost")
    sku_table = gr.Dataframe(label="This product, 12 weeks", interactive=False)
    gr.Markdown("### All 500 products at this stockout cost")
    overall = gr.Dataframe(interactive=False)
    gr.Markdown(FOOTER)

    inputs = [store, item, stockout]
    for control in inputs:
        control.change(sku_view, inputs, [orders_plot, cost_plot, sku_table])
    stockout.change(overall_table, stockout, overall)
    demo.load(sku_view, inputs, [orders_plot, cost_plot, sku_table])
    demo.load(overall_table, stockout, overall)

if __name__ == "__main__":
    demo.launch()
