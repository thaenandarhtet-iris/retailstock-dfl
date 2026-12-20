"""
Method 3: decision-focused PyTorch model.

The same network and inputs as the two-stage model, but with one output, the order quantity q itself, trained end to
end on the cost it will be scored on:

    loss = mean over examples of  scale * (h * max(q - D, 0) + p * max(D - q, 0))

where q and D are in scaled units and `scale` turns the cost back into units, so every SKU counts by its real cost
(the same weighting as the total holdout cost). This is the pinball (quantile) loss at the critical ratio p/(p+h).
There is no separate safety-stock step: one model per stockout cost p, and its output is the order.

Usage:
    python -m src.decision_focused
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

from src.config import HOLDING_COST, PROCESSED, RESULTS, ROOT, SEED, STOCKOUT_GRID
from src.costs import critical_ratio, summarize, summary_frame
from src.data import load_sales
from src.features import Examples, Splits, prepare
from src.model import make_model, predict, train

MODEL_DIR = ROOT / "models"


def weekly_target(examples: Examples) -> torch.Tensor:
    """(n, 1) total scaled demand over the 7 days."""
    return examples.target.sum(dim=1, keepdim=True)


def newsvendor_loss(stockout_cost: float, holding_cost: float = HOLDING_COST):
    def loss(q: torch.Tensor, demand: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        cost = holding_cost * torch.relu(q - demand) + stockout_cost * torch.relu(demand - q)
        return (cost.squeeze(1) * scale).mean()
    return loss


def fit(splits: Splits, stockout_cost: float, seed: int = SEED, **train_kwargs) -> nn.Module:
    model = make_model(splits.train, n_out=1, seed=seed)
    train(model, splits.train, splits.val, newsvendor_loss(stockout_cost), target_fn=weekly_target, seed=seed,
          **train_kwargs)
    return model


def order_units(model: nn.Module, examples: Examples) -> np.ndarray:
    return np.maximum(predict(model, examples)[:, 0] * examples.scale.numpy(), 0)


def holdout_frame(splits: Splits) -> pd.DataFrame:
    hold = splits.holdout
    return hold.keys.rename(columns={"origin": "week_start"}).assign(
        demand=(hold.target.numpy() * hold.scale.numpy()[:, None]).sum(axis=1).round())


def summarize_decision_focused(frame: pd.DataFrame) -> pd.DataFrame:
    rows = [{"method": "decision_focused", "stockout_cost": p, "critical_ratio": round(critical_ratio(p), 4),
             **summarize(frame[f"q_p{p:g}"], frame["demand"], p), "forecast_wape": np.nan}
            for p in STOCKOUT_GRID]
    return summary_frame(rows)


def main():
    torch.set_num_threads(4)
    splits = prepare(load_sales())
    frame = holdout_frame(splits)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for p in STOCKOUT_GRID:
        print(f"stockout cost p = {p:g} (critical ratio {critical_ratio(p):.2f})")
        model = fit(splits, p)
        frame[f"q_p{p:g}"] = order_units(model, splits.holdout)
        torch.save(model.state_dict(), MODEL_DIR / f"decision_focused_p{p:g}.pt")

    summary = summarize_decision_focused(frame)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    frame.round({c: 4 for c in frame.select_dtypes("number").columns}).to_csv(
        PROCESSED / "decisions_decision_focused.csv", index=False)
    summary.to_csv(RESULTS / "decision_focused_costs.csv", index=False)
    print(summary.drop(columns=["forecast_wape", "decisions"]).to_string(index=False))


if __name__ == "__main__":
    main()
