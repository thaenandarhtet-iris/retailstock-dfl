from pathlib import Path

import pandas as pd

from src.config import data_path


def load_sales(path: Path | None = None) -> pd.DataFrame:
    """Daily sales with columns date, store, item, sales, sorted by store, item, date."""
    path = path or data_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; download train.csv from Kaggle into data/raw/ (see README)")
    sales = pd.read_csv(path, parse_dates=["date"])
    return sales.sort_values(["store", "item", "date"]).reset_index(drop=True)
