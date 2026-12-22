import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

# train.csv is not redistributable. Look in this repo first, then in a sibling RetailStock checkout.
# RETAILSTOCK_DATA overrides both.
_DATA_CANDIDATES = [
    ROOT / "data" / "raw" / "train.csv",
    ROOT.parent / "retailstock-demand-forecaster" / "data" / "raw" / "train.csv",
]

HOLDOUT_START = pd.Timestamp("2017-10-03")   # first of RetailStock's 90 holdout days
HORIZON = 7                                  # each order covers 7 days (the lead time)
HOLDOUT_WEEKS = 12                           # 12 full weeks; the last 6 holdout days are dropped
VAL_WEEKS = 12                               # the 12 weeks right before the holdout
VAL_START = HOLDOUT_START - pd.Timedelta(weeks=VAL_WEEKS)

HOLDING_COST = 1.0
STOCKOUT_COST = 19.0                         # critical ratio 19 / (19 + 1) = 0.95
STOCKOUT_GRID = (4.0, 9.0, 19.0, 49.0)       # sensitivity table: ratios 0.80, 0.90, 0.95, 0.98

SEED = 42


def data_path() -> Path:
    override = os.environ.get("RETAILSTOCK_DATA")
    if override:
        return Path(override)
    for path in _DATA_CANDIDATES:
        if path.exists():
            return path
    return _DATA_CANDIDATES[0]
