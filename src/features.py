"""
Model inputs for one global model across all SKUs.

One example = one SKU on one origin day. Its inputs use only sales strictly before the origin:
    - the last 56 daily sales, divided by the SKU's scale
    - the mean of the last 7, 28 and 56 days (scaled)
    - day of week of the origin, the month of each of the 7 target days, store and item (as embedding indices)
      (the month of every target day matters: a week starting Oct 31 is mostly November)
Its target is the 7 daily sales from the origin on (scaled), for the two-stage model, or their sum for the cost model.

The scale is each SKU's mean daily sales before VAL_START, so it never depends on validation or holdout days.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from src.config import HORIZON, VAL_START
from src.windows import week_starts

N_LAGS = 56
ROLLING = (7, 28, 56)


@dataclass
class SalesMatrix:
    keys: pd.DataFrame        # store, item per row
    dates: pd.DatetimeIndex   # one column per day
    values: np.ndarray        # (n_skus, n_days) float32

    @property
    def n_skus(self) -> int:
        return len(self.keys)


def sales_matrix(sales: pd.DataFrame) -> SalesMatrix:
    wide = sales.pivot(index=["store", "item"], columns="date", values="sales").sort_index()
    dates = pd.DatetimeIndex(wide.columns)
    if wide.isna().any().any() or len(dates) != (dates[-1] - dates[0]).days + 1:
        raise ValueError("sales must have every SKU on every day, with no gaps")
    return SalesMatrix(wide.index.to_frame(index=False), dates, wide.to_numpy(dtype=np.float32))


def sku_scale(matrix: SalesMatrix) -> np.ndarray:
    """Mean daily sales per SKU before validation starts (at least 1, to avoid dividing by ~0)."""
    before = matrix.dates < VAL_START
    return np.maximum(matrix.values[:, before].mean(axis=1), 1.0).astype(np.float32)


def training_origins(matrix: SalesMatrix) -> pd.DatetimeIndex:
    """Every day with 56 days of history whose 7-day target ends before validation starts."""
    last_start = VAL_START - pd.Timedelta(days=HORIZON)
    return matrix.dates[N_LAGS:][matrix.dates[N_LAGS:] <= last_start]


@dataclass
class Examples:
    lags: torch.Tensor        # (n, 56) scaled
    extra: torch.Tensor       # (n, 3) scaled rolling means
    store: torch.Tensor       # (n,) long, 0-based
    item: torch.Tensor        # (n,) long, 0-based
    dow: torch.Tensor         # (n,) long, 0 = Monday
    month: torch.Tensor       # (n, 7) long, month of each target day, 0 = January
    target: torch.Tensor      # (n, 7) scaled daily sales from the origin
    scale: torch.Tensor       # (n,) the SKU's scale, to turn outputs back into units
    keys: pd.DataFrame        # store, item, origin per example

    def inputs(self) -> tuple[torch.Tensor, ...]:
        return self.lags, self.extra, self.store, self.item, self.dow, self.month

    def __len__(self) -> int:
        return len(self.target)


def target_months(origins: pd.DatetimeIndex) -> np.ndarray:
    """(n_origins, 7) month index (0-11) of each of the 7 days each order covers. Known in advance: it is the calendar."""
    days = origins.to_numpy()[:, None] + np.arange(HORIZON) * np.timedelta64(1, "D")
    return pd.DatetimeIndex(days.ravel()).month.to_numpy().reshape(len(origins), HORIZON) - 1


def build_examples(matrix: SalesMatrix, origins: pd.DatetimeIndex, scale: np.ndarray) -> Examples:
    """Examples ordered SKU-major: all origins for the first SKU, then the next SKU, and so on."""
    t = matrix.dates.get_indexer(origins)
    if (t < 0).any():
        raise ValueError("some origins are outside the sales dates")
    if (t < N_LAGS).any() or (t + HORIZON > len(matrix.dates)).any():
        raise ValueError(f"every origin needs {N_LAGS} days before it and {HORIZON} days from it")

    n_skus, n_orig = matrix.n_skus, len(origins)
    lag_idx = t[:, None] + np.arange(-N_LAGS, 0)          # (n_orig, 56): days t-56 .. t-1
    tgt_idx = t[:, None] + np.arange(0, HORIZON)          # (n_orig, 7):  days t .. t+6
    s = scale[:, None, None]
    lags = (matrix.values[:, lag_idx] / s).reshape(n_skus * n_orig, N_LAGS)
    target = (matrix.values[:, tgt_idx] / s).reshape(n_skus * n_orig, HORIZON)
    extra = np.stack([lags[:, -w:].mean(axis=1) for w in ROLLING], axis=1)

    store_codes = pd.factorize(matrix.keys["store"], sort=True)[0]
    item_codes = pd.factorize(matrix.keys["item"], sort=True)[0]
    keys = pd.DataFrame({
        "store": np.repeat(matrix.keys["store"].to_numpy(), n_orig),
        "item": np.repeat(matrix.keys["item"].to_numpy(), n_orig),
        "origin": np.tile(origins.to_numpy(), n_skus),
    })

    def long(a):
        return torch.as_tensor(np.asarray(a), dtype=torch.long)

    return Examples(
        lags=torch.from_numpy(np.ascontiguousarray(lags, dtype=np.float32)),
        extra=torch.from_numpy(extra.astype(np.float32)),
        store=long(np.repeat(store_codes, n_orig)),
        item=long(np.repeat(item_codes, n_orig)),
        dow=long(np.tile(origins.day_of_week, n_skus)),
        month=long(np.tile(target_months(origins), (n_skus, 1))),
        target=torch.from_numpy(np.ascontiguousarray(target, dtype=np.float32)),
        scale=torch.from_numpy(np.repeat(scale, n_orig)),
        keys=keys,
    )


@dataclass
class Splits:
    train: Examples
    val: Examples
    holdout: Examples


def prepare(sales: pd.DataFrame) -> Splits:
    """Training examples (every day before validation), plus the 12 validation and 12 holdout week starts."""
    matrix = sales_matrix(sales)
    scale = sku_scale(matrix)
    return Splits(
        train=build_examples(matrix, training_origins(matrix), scale),
        val=build_examples(matrix, week_starts("val"), scale),
        holdout=build_examples(matrix, week_starts("holdout"), scale),
    )
