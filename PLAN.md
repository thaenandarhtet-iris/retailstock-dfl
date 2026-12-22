# retailstock-dfl: plan

Decisions from the grill session on Dec 20, 2026. Full brief: `../01_PYTORCH_DECISION_FOCUSED_INVENTORY.md`.

## Goal
Train a PyTorch model to choose weekly stock levels directly (decision-focused), and show whether it costs less than Prophet plus safety stock on the same 500 SKUs, the same 12 holdout weeks and the same information.

This is a separate repo. retailstock-demand-forecaster is only read from (`data/raw/train.csv`) and is never changed.

## Decisions

| # | Topic | Decision |
|---|---|---|
| 1 | Baseline | Recompute Prophet + safety stock on all 90 holdout days, scored the same way as the new models. RetailStock's published 16,795 units / 92.9% covers only holdout days 46-90 (see `plan_sku` in its `src/inventory.py`), so it is not quoted as the baseline. |
| 2 | Decision unit | One order-up-to decision per SKU per week: 12 non-overlapping 7-day weeks starting Tue 2017-10-03 (through 2017-12-25), dropping the last 6 days. 500 x 12 = 6,000 decisions. |
| 3 | Information | Rolling origin for every method: the order for week k uses actual sales up to the day before week k starts. Prophet is refit for each of the 12 week starts for each SKU (about 6,000 fits). |
| 4 | Environment | New venv for this repo with torch (CPU), pandas, numpy, scipy, pytest. **No Prophet.** The weekly Prophet refit is `scripts/prophet_weekly.py`, which lives in this repo but you run it once with RetailStock's Python 3.11 venv. It writes `data/prophet_weekly.csv`, and the main pipeline reads that file. |
| 5 | Scope | Everything in the brief is planned. If the plain cost-trained model is not done by **Jan 3**, the store-budget (cvxpylayers) stretch and the LSTM/CNN move to "future work" and the Jan 9 ship date holds. |
| 6 | Reproducibility | The byte-for-byte `results/summary.csv` check runs on the Mac. CI trains on a tiny dataset and checks with a tolerance. |
| 7 | CI data | Tests generate a small synthetic sales file (for example 2 stores x 3 items x 3 years). `train.csv` is never committed. |
| 8 | Leftover stock | Weeks are independent: leftovers pay holding cost and are not carried over. Stated in README limitations. This keeps the newsvendor = pinball-loss equivalence exact. |

## Settled in M1 (Dec 20)
- **Validation slice:** the 12 weeks 2017-07-11 to 2017-10-02. It is used for safety-stock sigma and, from M2 on, for early stopping. It never overlaps the holdout.
- **Prophet:** refit at all 24 week starts (12 validation + 12 holdout) per SKU, 12,000 fits, about 6 minutes on 10 cores. The output is `data/processed/prophet_daily.csv` (forecasts only, no actual sales). It is committed, so `python -m src.baseline` reruns without Prophet installed.
- **Safety stock:** sigma = std of Prophet's daily errors over the 84 validation days per SKU; q = 7-day forecast + z·sigma·√7, with z = Φ⁻¹(p/(p+h)). This is RetailStock's formula. It assumes the daily errors are independent; that goes in the README limitations.
- **Leakage tests:** these are perturbation tests. Changing every holdout sale must change neither sigma nor any order quantity.
- **Baseline result (`results/baseline_costs.csv`):** at p = 19, total cost 314,519, service 95.6%, 257,081 units left over. The weekly forecast WAPE is 5.0%. That is a weekly-total WAPE, so it does not compare with RetailStock's daily 11.6%.
- **Files with actual sales** (`data/processed/decisions_baseline.csv`) stay local and are gitignored. M4's demo needs actual demand, so M4 must decide how to ship it (for example, the demo downloads from Kaggle, or it shows synthetic data).

## Open risks
- First PyTorch project, with a Hive interview landing in some week. The Jan 3 cut rule in decision 5 is the safety valve.
- Python version: the venv uses Python 3.13 (torch 2.16 installed cleanly on Dec 20). CI should pin 3.13 too.
- Rolling-origin features: the weekly windowing must never put any day from week k or later into the features for week k. This is the riskiest code; it gets its own test.
- The decision-focused model may not win at p = 19. Report honestly where it does and does not win (the sensitivity table).

## Test plan (pytest)
- Cost function: hand-computed cases, q = D, q = 0, and vectorized vs scalar agreement.
- No leakage: for every SKU and week, the latest feature date is before the week start, and the latest training date is before 2017-10-03.
- Week windowing: exactly 12 weeks, starting 2017-10-03, each 7 days long, with no overlap.
- Direction sanity: at p = h the cost-trained q is close to the median; at p = 19 it sits above the MSE model's mean.
- Prophet CSV contract: `prophet_weekly.csv` has 6,000 rows, one per (store, item, week), with no missing values.
- Reproducibility: exact on the Mac, with a tolerance on the tiny CI dataset.

## Milestones
M0 PyTorch basics notebook (Dec 22-24) → M1 data, weekly windows, leakage test, Prophet weekly CSV, baseline cost (Dec 27) → M2 MSE model (Dec 30) → M3 cost-trained model, results and sensitivity table (Jan 3; cut rule applies) → M4 HF Spaces demo (Jan 7) → M5 README, CI, ship (Jan 9).

## Out of scope
GPU, large hyperparameter sweeps, price/promo features, paid hosting, any change to retailstock-demand-forecaster, carrying stock between weeks.
