"""Classification metrics on FINISHED drawings of the test split + CPU latency.

    python -m evaluation.evaluate_cnn --model models/cnn.pt

Writes to docs/results/<arch>/: metrics.json, classification_report.csv,
confusion_matrix.png, confusion_matrix_normalized.png, per_class_f1.png,
top_confused_pairs.csv, latency.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from sketchml.config import DATA_DIR, MODELS_DIR
from sketchml.data_store import DrawingSet
from sketchml.strokes import render


def latency(predictor, drawings, runs: int = 200) -> dict:
    """Single-drawing latency, like one live request. Reported in milliseconds."""
    import torch

    def timeit(fn):
        for d in drawings[:10]:
            fn(d)  # warm-up
        ts = []
        for d in (drawings * (runs // len(drawings) + 1))[:runs]:
            t0 = time.perf_counter(); fn(d); ts.append((time.perf_counter() - t0) * 1000)
        return {"mean_ms": float(np.mean(ts)), "p50_ms": float(np.percentile(ts, 50)),
                "p95_ms": float(np.percentile(ts, 95))}

    out = {"torch_threads": torch.get_num_threads(), "device": str(predictor.device),
           "end_to_end_predict": timeit(lambda d: predictor.predict(d, 5))}
    if predictor.arch == "cnn":
        out["render_only"] = timeit(lambda d: render(d, predictor.img_size))
        x = predictor.to_tensor(drawings[:1])
        with torch.inference_mode():
            out["model_forward_batch1"] = timeit(lambda d: predictor.model(x))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=MODELS_DIR / "cnn.pt")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR / "processed")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--latency-runs", type=int, default=200)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sketchml.inference import load_predictor

    predictor = load_predictor(args.model)
    classes = predictor.classes
    ds = DrawingSet.load(args.data_dir / f"{args.split}.npz")
    out = args.out or Path("docs/results") / predictor.arch
    out.mkdir(parents=True, exist_ok=True)

    drawings = [ds.get(i) for i in range(len(ds))]
    y = ds.labels.astype(int)
    probs = predictor.predict_proba(drawings)
    pred = probs.argmax(1)
    top5 = np.argsort(-probs, axis=1)[:, :5]
    C = len(classes)

    rep = classification_report(y, pred, labels=list(range(C)), target_names=classes, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(out / "classification_report.csv")
    metrics = {"split": args.split, "n_drawings": int(len(y)), "num_classes": C,
               "top1_accuracy": float((pred == y).mean()),
               "top5_accuracy": float((top5 == y[:, None]).any(1).mean()),
               "macro_precision": rep["macro avg"]["precision"], "macro_recall": rep["macro avg"]["recall"],
               "macro_f1": rep["macro avg"]["f1-score"], "weighted_f1": rep["weighted avg"]["f1-score"],
               "mean_confidence_when_correct": float(probs.max(1)[pred == y].mean()),
               "mean_confidence_when_wrong": float(probs.max(1)[pred != y].mean()) if (pred != y).any() else None}
    cm = confusion_matrix(y, pred, labels=list(range(C)))
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)

    for name, mat, fmt in (("confusion_matrix", cm, "d"), ("confusion_matrix_normalized", cmn, ".2f")):
        s = max(8, C * 0.28)
        fig, ax = plt.subplots(figsize=(s, s * 0.85))
        sns.heatmap(mat, ax=ax, cmap="Blues", xticklabels=classes, yticklabels=classes,
                    annot=C <= 20, fmt=fmt, cbar=True, square=True)
        ax.set(xlabel="predicted", ylabel="true", title=f"{predictor.arch.upper()} {name.replace('_', ' ')}")
        plt.xticks(rotation=90, fontsize=7); plt.yticks(fontsize=7)
        fig.tight_layout(); fig.savefig(out / f"{name}.png", dpi=130); plt.close(fig)

    f1 = pd.Series({c: rep[c]["f1-score"] for c in classes}).sort_values()
    fig, ax = plt.subplots(figsize=(6, max(4, C * 0.2)))
    f1.plot.barh(ax=ax, color="#4757e6"); ax.set(xlabel="F1", title="Per-class F1 (worst at the bottom)")
    plt.yticks(fontsize=7); fig.tight_layout(); fig.savefig(out / "per_class_f1.png", dpi=130); plt.close(fig)

    off = [(classes[i], classes[j], int(cm[i, j])) for i in range(C) for j in range(C) if i != j and cm[i, j] > 0]
    pd.DataFrame(sorted(off, key=lambda r: -r[2])[:20], columns=["true", "predicted", "count"]).to_csv(
        out / "top_confused_pairs.csv", index=False)

    metrics["latency"] = latency(predictor, drawings[:50], args.latency_runs)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "latency"}, indent=2))
    print("latency:", json.dumps(metrics["latency"], indent=2))
    print("Results written to", out)


if __name__ == "__main__":
    main()
