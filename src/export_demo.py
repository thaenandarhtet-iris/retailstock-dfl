"""
Write the data the demos read, into demo/data/ (local Gradio app) and space/data/ (the static Hugging Face Space).

    decisions.csv    one row per SKU-week: actual weekly demand and each method's order at each stockout cost
    sensitivity.csv  a copy of results/sensitivity.csv (all-500-SKU totals)

Only weekly holdout totals leave this repo's local data, never daily sales (Kaggle's data is not redistributable).

Usage (after src.baseline, src.two_stage, src.decision_focused and src.results):
    python -m src.export_demo
"""
import shutil

import pandas as pd

from src.config import PROCESSED, RESULTS, ROOT, STOCKOUT_GRID

DEMO_DATA = ROOT / "demo" / "data"
SPACE_DATA = ROOT / "space" / "data"
SOURCES = {
    "prophet": "decisions_baseline.csv",
    "two_stage": "decisions_two_stage.csv",
    "decision_focused": "decisions_decision_focused.csv",
}
KEYS = ["store", "item", "week_start"]


def combine(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join the three methods' decisions on SKU-week; demand must agree across them."""
    combined = None
    for method, frame in frames.items():
        cols = {f"q_p{p:g}": f"{method}_p{p:g}" for p in STOCKOUT_GRID}
        part = frame[KEYS + ["demand"] + list(cols)].rename(columns=cols)
        if combined is None:
            combined = part
            continue
        combined = combined.merge(part, on=KEYS, how="outer", suffixes=("", "_other"), validate="one_to_one")
        if combined["demand_other"].isna().any() or (combined["demand"] != combined["demand_other"]).any():
            raise ValueError(f"{method} decisions do not cover the same SKU-weeks or demand as the others")
        combined = combined.drop(columns="demand_other")
    order_cols = [c for c in combined.columns if c not in KEYS + ["demand"]]
    combined[order_cols] = combined[order_cols].round(1)
    combined["demand"] = combined["demand"].astype(int)
    return combined.sort_values(KEYS).reset_index(drop=True)


def main():
    frames = {m: pd.read_csv(PROCESSED / f) for m, f in SOURCES.items()}
    demo = combine(frames)
    for folder in (DEMO_DATA, SPACE_DATA):
        folder.mkdir(parents=True, exist_ok=True)
        demo.to_csv(folder / "decisions.csv", index=False)
        shutil.copyfile(RESULTS / "sensitivity.csv", folder / "sensitivity.csv")
        print(f"wrote {len(demo)} SKU-weeks to {(folder / 'decisions.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
