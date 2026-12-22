---
title: Weekly Stocking Decisions
emoji: 📦
colorFrom: gray
colorTo: green
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
license: mit
short_description: Prophet vs PyTorch for weekly inventory orders, 500 SKUs
---

# Weekly stocking decisions

Pick a store, an item and a stockout cost, and compare three ways of choosing each week's order quantity against
actual demand over 12 holdout weeks (Oct 3 to Dec 25, 2017):

- Prophet forecast + safety stock
- A global PyTorch forecast + the same safety-stock rule
- The same PyTorch network trained directly on the inventory cost (decision-focused)

Orders are precomputed by the code in [retailstock-dfl](https://github.com/thaenandarhtet-iris/retailstock-dfl).
This Space only reads `data/decisions.csv` (weekly totals per product) and `data/sensitivity.csv`.

Data: weekly totals derived from Kaggle's
[Store Item Demand Forecasting Challenge](https://www.kaggle.com/competitions/demand-forecasting-kernels-only).
The raw daily data is not included.
