"""
Rolling-origin Prophet forecasts: for every SKU and every week start (12 validation + 12 holdout), fit Prophet on
the sales before that day and forecast the 7 days of the week.

This repo's own environment does not include Prophet. Run this once with RetailStock's environment, from the repo root:

    ../retailstock-demand-forecaster/venv/bin/python -m scripts.prophet_weekly            # all 500 SKUs
    ../retailstock-demand-forecaster/venv/bin/python -m scripts.prophet_weekly --limit 10 # timing check

Writes data/processed/prophet_daily.csv: store, item, origin, date, yhat (forecasts only, no actual sales).
Prophet settings match RetailStock's src/forecast.py.
"""
import argparse
import logging
import time

import pandas as pd
from joblib import Parallel, delayed
from prophet import Prophet

from src.config import PROCESSED
from src.data import load_sales
from src.windows import all_origins, history_before, week_days

OUTPUT = PROCESSED / "prophet_daily.csv"


def forecast_week(sku: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    history = history_before(sku, origin)
    model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
    model.fit(pd.DataFrame({"ds": history["date"], "y": history["sales"]}))
    days = week_days(origin)
    yhat = model.predict(pd.DataFrame({"ds": days}))["yhat"].clip(lower=0).to_numpy()
    return pd.DataFrame({"origin": origin, "date": days, "yhat": yhat})


def forecast_sku(store: int, item: int, sku: pd.DataFrame) -> pd.DataFrame:
    logging.getLogger("cmdstanpy").disabled = True
    weeks = [forecast_week(sku, origin) for origin in all_origins()]
    return pd.concat(weeks, ignore_index=True).assign(store=store, item=item)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, help="only the first N SKUs (for a timing check)")
    parser.add_argument("--jobs", type=int, default=-1, help="parallel workers (default: all cores)")
    args = parser.parse_args()

    sales = load_sales()
    skus = list(sales.groupby(["store", "item"]))[: args.limit]
    started = time.time()
    parts = Parallel(n_jobs=args.jobs)(delayed(forecast_sku)(store, item, sku) for (store, item), sku in skus)
    elapsed = time.time() - started

    result = pd.concat(parts, ignore_index=True)[["store", "item", "origin", "date", "yhat"]]
    result["yhat"] = result["yhat"].round(4)
    output = OUTPUT if args.limit is None else OUTPUT.with_name(f"prophet_daily_limit{args.limit}.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f"{len(skus)} SKUs x {len(all_origins())} weeks = {len(skus) * len(all_origins())} fits "
          f"in {elapsed:.0f}s -> {output.relative_to(PROCESSED.parent.parent)} ({len(result)} rows)")


if __name__ == "__main__":
    main()
