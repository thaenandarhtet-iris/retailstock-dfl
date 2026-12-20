"""The global MLP shared by the two-stage and the decision-focused methods, and a training loop with early stopping."""
import time
from collections.abc import Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import HORIZON
from src.features import N_LAGS, ROLLING, Examples


class GlobalMLP(nn.Module):
    """
    One network for every SKU. Inputs: scaled lags and rolling means, plus learned embeddings for store, item,
    day of week and the month of each of the 7 days covered. `n_out` is 7 for a daily forecast (two-stage) or 1
    for an order quantity (cost-trained).
    """

    def __init__(self, n_stores: int, n_items: int, n_out: int, hidden: int = 128):
        super().__init__()
        self.store = nn.Embedding(n_stores, 4)
        self.item = nn.Embedding(n_items, 8)
        self.dow = nn.Embedding(7, 3)
        self.month = nn.Embedding(12, 3)
        n_in = N_LAGS + len(ROLLING) + 4 + 8 + 3 + 3 * HORIZON
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_out),
        )

    def forward(self, lags, extra, store, item, dow, month):
        x = torch.cat([lags, extra, self.store(store), self.item(item), self.dow(dow),
                       self.month(month).flatten(1)], dim=1)
        return self.net(x)


def make_model(examples: Examples, n_out: int, seed: int, hidden: int = 128) -> GlobalMLP:
    torch.manual_seed(seed)
    return GlobalMLP(int(examples.store.max()) + 1, int(examples.item.max()) + 1, n_out, hidden)


LossFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]   # (output, target, scale) -> loss


def _dataset(examples: Examples, target: torch.Tensor) -> TensorDataset:
    return TensorDataset(*examples.inputs(), target, examples.scale)


def evaluate(model: nn.Module, loader: DataLoader, loss_fn: LossFn) -> float:
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for *x, y, s in loader:
            total += loss_fn(model(*x), y, s).item() * len(y)
            n += len(y)
    return total / n


def train(model: nn.Module, train_ex: Examples, val_ex: Examples, loss_fn: LossFn,
          target_fn: Callable[[Examples], torch.Tensor], seed: int, max_epochs: int = 40, patience: int = 5,
          lr: float = 1e-3, batch_size: int = 1024, verbose: bool = True) -> list[tuple[float, float]]:
    """Adam with early stopping on validation loss; restores the best epoch's weights. Returns (train, val) per epoch."""
    generator = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(_dataset(train_ex, target_fn(train_ex)), batch_size=batch_size, shuffle=True,
                          generator=generator)
    val_dl = DataLoader(_dataset(val_ex, target_fn(val_ex)), batch_size=8192)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best, best_state, bad, history = float("inf"), None, 0, []
    for epoch in range(max_epochs):
        started = time.time()
        model.train()
        running, n = 0.0, 0
        for *x, y, s in train_dl:
            optimizer.zero_grad()
            loss = loss_fn(model(*x), y, s)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(y)
            n += len(y)
        val_loss = evaluate(model, val_dl, loss_fn)
        history.append((running / n, val_loss))
        if verbose:
            print(f"  epoch {epoch + 1:2d}  train {running / n:.5f}  val {val_loss:.5f}  ({time.time() - started:.1f}s)")
        if val_loss < best:
            best, bad = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return history


def predict(model: nn.Module, examples: Examples) -> np.ndarray:
    """Raw model outputs (scaled units), shape (n, n_out)."""
    model.eval()
    with torch.no_grad():
        return model(*examples.inputs()).numpy()
