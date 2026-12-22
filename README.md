# retailstock-dfl: Training Neural Networks for Stocking Decisions

[![tests](https://github.com/thaenandarhtet-iris/retailstock-dfl/actions/workflows/tests.yml/badge.svg)](https://github.com/thaenandarhtet-iris/retailstock-dfl/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-ee4c2c.svg)](https://pytorch.org)
[![Live demo](https://img.shields.io/badge/demo-Hugging%20Face-ffcc4d.svg)](https://huggingface.co/spaces/iris-htet/retailstock-dfl)

Each week, a store has to decide how much of each product to stock for the next 7 days. Too little loses sales; too
much ties up cash. This project scores three ways of making that decision on 500 products (10 stores × 50 items)
over 12 held-out weeks, using the same data and baseline as
[RetailStock](https://github.com/thaenandarhtet-iris/retailstock-demand-forecaster): RetailStock's Prophet forecast
plus a safety-stock buffer, a single PyTorch network forecasting every product plus the same buffer, and the same
network trained **end to end on the inventory cost** (decision-focused learning), so it outputs the order itself.
Every method is charged the same cost, sees only sales from before each week, and is scored on the same 6,000
product-weeks.

**Live demo:** [huggingface.co/spaces/iris-htet/retailstock-dfl](https://huggingface.co/spaces/iris-htet/retailstock-dfl).
Pick a store, an item and a stockout cost, and compare each method's weekly orders with actual demand.

## Results

Total cost over the 12 holdout weeks (Oct 3 to Dec 25, 2017), 500 products, with a holding cost of 1 per unit left
over and a stockout cost of 19 per unit short (a 95% service target). Lower is better.

<!-- table:headline -->
| Method | Total cost | vs Prophet | Service level | Units left over | Units short |
|---|---:|---:|---:|---:|---:|
| Prophet + safety stock (RetailStock) | 314,519 | baseline | 95.6% | 257,081 | 3,023 |
| PyTorch forecast + safety stock | **265,892** | −15.5% | 93.8% | 197,133 | 3,619 |
| PyTorch trained on the cost (decision-focused) | 272,814 | −13.3% | 92.3% | 183,648 | 4,693 |
<!-- /table:headline -->

**Sensitivity to the stockout cost.** Each column is total holdout cost; the decision-focused model is retrained for
each stockout cost.

<!-- table:sensitivity -->
| Stockout cost p | Target service p/(p+1) | Prophet + SS | PyTorch + SS | Decision-focused |
|---:|---:|---:|---:|---:|
| 4 | 0.80 | 208,722 | **176,512 (−15.4%)** | 182,271 (−12.7%) |
| 9 | 0.90 | 265,105 | **223,430 (−15.7%)** | 234,000 (−11.7%) |
| 19 | 0.95 | 314,519 | **265,892 (−15.5%)** | 272,814 (−13.3%) |
| 49 | 0.98 | 373,703 | **311,451 (−16.7%)** | 314,578 (−15.8%) |
<!-- /table:sensitivity -->

**Forecast accuracy** of the two forecasting methods, before any safety stock:

<!-- table:forecast -->
| Forecast | Weekly WAPE, 6,000 product-weeks |
|---|---:|
| Prophet | 5.0% |
| PyTorch forecast | 4.3% |
<!-- /table:forecast -->

**What this shows.**

- **One global PyTorch model beats per-product Prophet** at every stockout cost: it forecasts more accurately and, with
  the same safety-stock rule, costs less while holding much less leftover stock.
- **Training on the decision did not beat "predict, then optimize" here.** The decision-focused model beats Prophet,
  but not the two-stage PyTorch model at any stockout cost; the gap is smallest at the highest one. This is a negative
  result for decision-focused learning on this problem, and an expected one: each week's newsvendor decision is
  independent and unconstrained, so a good forecast plus a well-calibrated buffer is already close to the best order,
  and the forecasting model learns from 7 daily targets per example where the cost model sees one weekly total.
  Decision-focused learning should matter more once decisions are coupled, for example by a shared weekly budget
  across a store's products, which is the natural next step (see Limitations).
- **Both PyTorch methods fall a little short of their service targets**, the cost model more so. Their leftover
  stock is far lower, which is where the savings come from.

Every number above is generated from `results/*.csv` by `python -m src.readme_tables`, and a test fails if the
README and the results files disagree.

## How it works

**The decision.** On the morning of each week start, choose an order-up-to quantity q per product for the next 7 days
(the 7-day lead time from RetailStock). The cost of a week is

```
cost = h · max(q − D, 0) + p · max(D − q, 0)        h = 1, p ∈ {4, 9, 19, 49}
```

where D is that week's actual demand. The cost-minimizing q is the p/(p+h) quantile of demand, so p = 19 matches
RetailStock's 95% service target. Weeks are scored independently (the newsvendor model).

**The split.** Training data ends 2017-07-10. The next 12 weeks (2017-07-11 to 2017-10-02) are **validation**, used
for early stopping and for sizing safety stock. The last 12 full weeks of 2017 are the **holdout**, used only for the
tables above. Every order is made with sales up to the day before its week (a rolling origin), for every method.

**The three methods.**

1. **Prophet + safety stock** ([src/baseline.py](src/baseline.py)). Prophet, with RetailStock's settings, is refit
   for every product at every week start (12,000 fits, [scripts/prophet_weekly.py](scripts/prophet_weekly.py)).
   q = 7-day forecast + z·σ·√7, with z the normal quantile at p/(p+h) and σ the standard deviation of Prophet's daily
   errors over the validation weeks. This is RetailStock's rule.
2. **PyTorch forecast + safety stock** ([src/two_stage.py](src/two_stage.py)). One MLP for all 500 products
   ([src/model.py](src/model.py)), trained with MSE on 795,000 examples to forecast the next 7 daily sales, then the
   same safety-stock rule on its own validation errors.
3. **Decision-focused** ([src/decision_focused.py](src/decision_focused.py)). The same network with one output, q,
   trained directly on the cost above (equivalent to the pinball loss at p/(p+h)), weighted so each product counts by
   its real cost. No separate safety-stock step; one model per stockout cost.

**The network's inputs** ([src/features.py](src/features.py)): the last 56 days of sales and their 7/28/56-day means,
divided by each product's average daily sales before validation, plus learned embeddings for store, item, the
weekday of the order, and the month of each of the 7 days it covers. Two hidden layers of 128 units, Adam, early
stopping on validation loss. Everything trains on a laptop CPU in minutes.

**Leakage checks.** The tests change every holdout sale and check that no input, safety-stock σ or order quantity
moves; they also check that every input window ends the day before its week.

New to PyTorch? [notebooks/00_pytorch_basics.ipynb](notebooks/00_pytorch_basics.ipynb) builds up the pieces used here
(tensors, autograd, the training loop, `Dataset`/`DataLoader`, early stopping) on a single product.

## Run it

Python 3.13.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download `train.csv` from the [Kaggle competition](https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data)
into `data/raw/` (or keep a RetailStock checkout next to this repo; it is found there automatically). Then:

```bash
make results     # baseline, both PyTorch methods, results tables, README tables, demo data (about 15 minutes)
make test        # pytest
make demo        # the Gradio version of the demo at http://localhost:7860 (pip install -r demo/requirements.txt first)
```

The Prophet forecasts are committed in `data/processed/prophet_daily.csv`, so `make results` does not need Prophet.
To regenerate them, run `make prophet` with RetailStock's environment (it needs `prophet` and `joblib`; about 6
minutes on 10 cores).

With the fixed seed, `make results` reproduces `results/*.csv` byte for byte on the same machine. Other CPUs can
differ in the last digits of PyTorch's arithmetic, so CI checks determinism within a run and tolerances on a small
synthetic dataset instead.

## Repository structure

```
src/
  config.py            dates, costs, paths
  data.py              load Kaggle's train.csv
  windows.py           validation and holdout weeks, the rolling-origin rule
  costs.py             the newsvendor cost and results columns
  baseline.py          method 1: Prophet + safety stock
  features.py          leakage-safe model inputs for all products
  model.py             the global MLP and training loop
  two_stage.py         method 2: PyTorch forecast + safety stock
  decision_focused.py  method 3: PyTorch trained on the cost
  results.py           results/summary.csv and results/sensitivity.csv
  readme_tables.py     README tables from results/
  export_demo.py       demo/data/ and space/data/ from the decision files
scripts/prophet_weekly.py   rolling Prophet refits (RetailStock's environment)
space/                 the live demo: a static page published as a Hugging Face Space
demo/                  the same demo as a Gradio app, for running locally
notebooks/             00_pytorch_basics.ipynb
results/               every number in this README
tests/                 pytest, on a synthetic dataset
```

## Data

Kaggle's [Store Item Demand Forecasting Challenge](https://www.kaggle.com/competitions/demand-forecasting-kernels-only):
913,000 daily sales rows, 10 stores × 50 items, 2013 to 2017. The raw data is not redistributable and is not in this
repo. The repo contains Prophet's forecasts (no sales), the results tables, and, for the demo, weekly demand totals for
the 12 holdout weeks.

## Limitations

- **Weeks are independent.** Leftover stock is charged and then forgotten; nothing carries into the next week. Real
  inventory carries over, which changes the optimal policy.
- **One small, very regular dataset.** The Kaggle data has smooth, stable weekly and yearly patterns, no prices,
  promotions or stockout flags. Results may not transfer to messier retail data.
- **A design choice was informed by holdout errors.** The first two-stage model only knew the month of the order day,
  and holdout errors showed it failing on the two weeks that cross into a new month. Giving the model the month of
  each covered day is principled (the calendar is known in advance), but it was found by looking at the holdout, so
  the two-stage numbers are somewhat optimistic. The first version lost to Prophet; its numbers are recorded in
  [PLAN.md](PLAN.md). No other change was made after seeing holdout results.
- **The PyTorch models are trained once.** Their weights only see data up to 2017-07-10, while Prophet is refit up
  to each week start. This favors Prophet.
- **Safety stock assumes independent daily errors** (σ·√7). The validation weeks are used both for early stopping and
  for σ, which makes σ slightly optimistic and may explain part of the PyTorch models' service shortfall.
- **One seed, one run.** No confidence intervals across seeds or alternative holdout periods.
- **Unconstrained decisions only.** The setting where decision-focused learning is expected to help most, coupled
  decisions such as a weekly budget or shelf capacity per store, is not implemented yet.

## License

MIT. See [LICENSE](LICENSE).
