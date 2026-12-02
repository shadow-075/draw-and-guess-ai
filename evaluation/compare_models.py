"""EXPERIMENTAL: compare CNN vs stroke-LSTM on the same test drawings and prefixes.

    python -m evaluation.compare_models --cnn models/cnn.pt --lstm models/lstm.pt
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from evaluation.common import stratified_indices
from evaluation.early_guess import accuracy_at_levels
from sketchml.config import DATA_DIR, MODELS_DIR
from sketchml.data_store import DrawingSet


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cnn", type=Path, default=MODELS_DIR / "cnn.pt")
    ap.add_argument("--lstm", type=Path, default=MODELS_DIR / "lstm.pt")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR / "processed")
    ap.add_argument("--n", type=int, default=3000, help="test drawings used (stratified)")
    ap.add_argument("--out", type=Path, default=Path("docs/results/compare"))
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sketchml.inference import load_predictor

    ds = DrawingSet.load(args.data_dir / "test.npz")
    idx = stratified_indices(ds.labels, args.n, 0)
    args.out.mkdir(parents=True, exist_ok=True)
    frames = []
    for name, path in (("CNN", args.cnn), ("LSTM", args.lstm)):
        pred = load_predictor(path)
        t0 = time.perf_counter()
        df = accuracy_at_levels(pred.predict_proba, ds, idx)
        df["model"] = name
        df["ms_per_drawing_incl_rendering"] = (time.perf_counter() - t0) * 1000 / (len(idx) * len(df))
        frames.append(df)
    res = pd.concat(frames)
    res.to_csv(args.out / "cnn_vs_lstm.csv", index=False)
    print(res.pivot(index="completion_pct", columns="model", values="top1_acc").round(4))

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for name, g in res.groupby("model"):
        ax.plot(g.completion_pct, g.top1_acc * 100, "o-", label=name)
    ax.set(xlabel="drawing completion (% of final ink)", ylabel="top-1 accuracy (%)", title="CNN vs LSTM")
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(args.out / "cnn_vs_lstm.png", dpi=130)
    print("Results written to", args.out)


if __name__ == "__main__":
    main()
