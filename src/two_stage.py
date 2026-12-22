"""
Method 2: two-stage ("predict, then optimize") PyTorch model.

Stage 1: one global MLP trained with MSE to forecast the next 7 daily sales for every SKU.
Stage 2: the same safety-stock rule as the Prophet baseline,
    q = 7-day forecast + z * sigma * sqrt(7),
with sigma = std of the model's daily errors over the 12 validation weeks.

The model is trained once, on examples whose targets end before validation starts, and early-stopped on the
validation weeks. At each holdout week its inputs are the 56 days before that week (rolling origin, like Prophet).

Usage:
    python -m src.two_stage
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.baseline import safety_stock_order, summarize_forecast_method
from src.config import PROCESSED, RESULTS, ROOT, SEED, STOCKOUT_GRID
from src.data import load_sales
from src.features import Examples, build_examples, sales_matrix, sku_scale, training_origins
from src.model import make_model, predict, train
from src.windows import week_starts

MODEL_PATH = ROOT / "models" / "two_stage.pt"


@dataclass
class Splits:
    train: Examples
    val: Examples
    holdout: Examples


def prepare(sales: pd.DataFrame) -> Splits:
    matrix = sales_matrix(sales)
    scale = sku_scale(matrix)
    return Splits(
        train=build_examples(matrix, training_origins(matrix), scale),
        val=build_examples(matrix, week_starts("val"), scale),
        holdout=build_examples(matrix, week_starts("holdout"), scale),
    )


def mse_loss(output: torch.Tensor, target: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return nn.functional.mse_loss(output, target)


def fit(splits: Splits, seed: int = SEED, **train_kwargs) -> nn.Module:
    model = make_model(splits.train, n_out=7, seed=seed)
    train(model, splits.train, splits.val, mse_loss, target_fn=lambda ex: ex.target, seed=seed, **train_kwargs)
    return model


def daily_forecast_units(model: nn.Module, examples: Examples) -> np.ndarray:
    """(n, 7) daily forecasts in units, floored at 0."""
    return np.maximum(predict(model, examples) * examples.scale.numpy()[:, None], 0)


def decisions(model: nn.Module, splits: Splits) -> pd.DataFrame:
    """One row per holdout SKU-week, with the same columns as the Prophet baseline's decisions."""
    val_units = splits.val.target.numpy() * splits.val.scale.numpy()[:, None]
    val_errors = val_units - daily_forecast_units(model, splits.val)
    sigma = (pd.DataFrame(val_errors).assign(**splits.val.keys[["store", "item"]])
             .melt(id_vars=["store", "item"]).groupby(["store", "item"])["value"].std().rename("sigma"))

    hold = splits.holdout
    frame = hold.keys.rename(columns={"origin": "week_start"}).assign(
        demand=(hold.target.numpy() * hold.scale.numpy()[:, None]).sum(axis=1).round(),
        forecast=daily_forecast_units(model, hold).sum(axis=1),
    ).merge(sigma.reset_index(), on=["store", "item"], how="left")
    for p in STOCKOUT_GRID:
        frame[f"q_p{p:g}"] = safety_stock_order(frame["forecast"], frame["sigma"], p)
    return frame


def main():
    torch.set_num_threads(4)
    splits = prepare(load_sales())
    print(f"{len(splits.train):,} training examples, {len(splits.val):,} validation, {len(splits.holdout):,} holdout")
    model = fit(splits)

    result = decisions(model, splits)
    summary = summarize_forecast_method(result, "two_stage")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    result.round({c: 4 for c in result.select_dtypes("number").columns}).to_csv(
        PROCESSED / "decisions_two_stage.csv", index=False)
    summary.to_csv(RESULTS / "two_stage_costs.csv", index=False)

    print(f"weekly forecast WAPE {summary.forecast_wape.iloc[0]:.1f}%")
    print(summary.drop(columns=["forecast_wape", "decisions"]).to_string(index=False))


if __name__ == "__main__":
    main()
