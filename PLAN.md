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

## Settled in M2 (Dec 20)
- **Model:** one global MLP (2 hidden layers of 128) over 795,000 training examples, one per SKU per day, with targets ending before 2017-07-11. Inputs: 56 scaled lags, 7/28/56-day means, and embeddings for store, item, the origin's weekday and the month of each of the 7 target days. Output: 7 daily sales. MSE loss, Adam, early stopping on the 12 validation weeks. About 2.5 minutes on CPU. Two runs gave byte-identical `results/two_stage_costs.csv` on the Mac (checked before the month fix; the training code is unchanged).
- **Scale:** each SKU's mean daily sales before 2017-07-11. Inputs and targets are divided by it.
- **Safety stock:** same rule as Prophet. Sigma is the std of the model's daily errors over the 84 validation days.
- **Not retrained on validation weeks:** the weights only ever see data up to 2017-07-10, while Prophet refits up to each week start. This disadvantages the PyTorch model. It goes in the README limitations.
- **Result (p = 19):** cost 265,892 vs Prophet's 314,519 (−15.5%), service 93.8% vs 95.6%, weekly WAPE 4.3% vs 5.0%. It is cheaper at every p in the grid. Service is just under target because the forecasts run 0.8% low.
- **Holdout caveat (must be in the README):** the first version gave the model only the month of the order day. Weekly holdout errors showed it failing on the two weeks that cross into a new month (Oct 31 and Nov 28). The fix (the month of each of the 7 days) is principled, because the calendar is known in advance, but it was **found by looking at holdout errors**. The pre-fix result (cost 401,966, WAPE 5.7%) is recorded here for honesty. From now on, model changes are judged on validation weeks only.

## Settled in M3 (Dec 20)
- **Model:** the same MLP and inputs as M2, with one output, q, trained on the newsvendor cost in real units (scaled cost × SKU scale, so SKUs count by their real cost). One model per p in {4, 9, 19, 49}, each early-stopped on validation cost. About 10 minutes for all four. The architecture is unchanged from M2: no tuning was done on the holdout.
- **Tables:** `python -m src.results` writes `results/summary.csv` (every method × every p, with % vs Prophet) and `results/sensitivity.csv`. A test checks that summary.csv regenerates byte for byte from the per-method files.
- **Result: decision-focused beats Prophet but loses to the two-stage model at every p.**

  | p | Prophet + SS | Two-stage + SS | Decision-focused |
  |---|---|---|---|
  | 4 | 208,722 | 176,512 (−15.4%) | 182,271 (−12.7%) |
  | 9 | 265,105 | 223,430 (−15.7%) | 234,000 (−11.7%) |
  | 19 | 314,519 | 265,892 (−15.5%) | 272,814 (−13.3%) |
  | 49 | 373,703 | 311,451 (−16.7%) | 314,578 (−15.8%) |

  The gap to two-stage is +3.3% at p = 4, +4.7% at p = 9, +2.6% at p = 19 and +1.0% at p = 49 (smallest at the highest p, not steadily narrowing). Decision-focused service at p = 19 is 92.3%, below the 95% the cost implies.
- **Likely reasons (to test on validation only, not the holdout):** (1) the two-stage model learns from 7 daily targets per example, while the cost model sees one weekly total; (2) the pinball gradient is only ever −h or +p, so training is noisier and early stopping fired around epoch 10; (3) with independent weeks and well-calibrated errors, forecast + z·σ is already close to the best order, so there is little left for end-to-end training to gain. That is a known result in the decision-focused learning literature for unconstrained newsvendor problems, and it is the reason the constrained stretch (store budget, cvxpylayers) is the more interesting test.
- **Resume line:** the brief's "decision-focused cut cost X%" claim holds against Prophet (−13.3% at p = 19), but the honest headline is that a global PyTorch model cut cost 15.5%, and training on the decision did not beat predict-then-optimize here.

## Settled in M4 (Dec 20)
- **Demo data (Iris's call):** the public Space ships only the 6,000 weekly holdout totals plus each method's orders (`demo/data/decisions.csv`, 540 KB), credits Kaggle, and states that the raw daily data is not included. `python -m src.export_demo` regenerates it from the local decision files.
- **App:** Gradio (`demo/app.py`), self-contained, reading precomputed orders only (no model or torch on the Space, so it starts fast). It shows a store and item picker, a stockout cost radio (4, 9, 19, 49: the only values with trained cost models), orders vs demand, running cost, a per-product table and the 500-product totals. A test checks that the demo's own cost sums reproduce `results/sensitivity.csv`.
- **Deployment (Dec 22):** Hugging Face now requires PRO to host Gradio apps on CPU, so the live demo is a free **static** Space, `space/index.html` with Chart.js, reading the same CSVs: https://huggingface.co/spaces/iris-htet/retailstock-dfl. Its numbers were checked against the Gradio app. The Gradio app in `demo/` stays for local use. A test checks that both read identical data.
- Gradio is only in `demo/requirements.txt`. The demo tests skip when it is not installed, so CI can stay light.

## Settled in M5 (Dec 20)
- **README:** results first (headline at p = 19, sensitivity, forecast accuracy), then how it works, how to run it, structure, data and limitations. The three tables are generated by `python -m src.readme_tables` between `<!-- table:... -->` markers, and `tests/test_readme.py` fails if they drift from `results/`. Prose contains no result numbers, so nothing is typed by hand. The pre-fix M2 numbers stay in this file, not the README.
- **One command:** `make results` reruns baseline → two-stage → decision-focused → tables → README → demo data. `make prophet` uses RetailStock's environment.
- **CI:** `.github/workflows/tests.yml` uses Python 3.13 and installs CPU-only torch, then runs pytest. Simulated locally from a clean copy with a fresh venv and no Kaggle data: 51 passed, 3 demo tests skipped (no gradio). It has not run on GitHub yet, because there is no remote.
- **Left for Iris:** create the GitHub repo and push the branches, deploy the Space (docs/DEPLOY_SPACE.md), add the Space link to the README, and email Kai Wang.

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
