"""HOW EARLY CAN THE AI GUESS?  -  accuracy vs completion and Time-to-First-Correct-Guess.

Two experiments on the held-out TEST split:

(1) Accuracy at completion levels.  completion = ink drawn so far / total ink of the
    finished drawing (see sketchml.strokes.prefix_by_ink). This needs the final drawing,
    so it is an OFFLINE quantity - the live app cannot know it.

(2) TFCG simulation. We replay each test drawing in real time using its recorded
    timestamps and "poll" the model every --tick-ms, exactly like the live app:
        tick k  ->  prefix = everything drawn up to k*tick_ms  ->  model top-1
    TFCG (Time-to-First-Correct-Guess) = first tick time at which top-1 == true label.
    We also apply the game's declaration rule (confidence >= threshold for N
    consecutive ticks) for several thresholds, to show the speed/precision trade-off.

    python -m evaluation.early_guess --model models/cnn.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.common import stratified_indices
from sketchml.config import COMPLETION_LEVELS, DATA_DIR, MODELS_DIR
from sketchml.data_store import DrawingSet
from sketchml.strokes import drawing_duration_ms, ink_length, prefix_by_ink, prefix_by_time


# ---------------------------------------------------------------- (1)
def accuracy_at_levels(predict_fn, ds: DrawingSet, indices, levels=COMPLETION_LEVELS) -> pd.DataFrame:
    rows = []
    y = ds.labels[indices]
    full = [ds.get(i) for i in indices]
    for lv in levels:
        probs = predict_fn([prefix_by_ink(d, lv / 100.0) for d in full])
        order = np.argsort(-probs, axis=1)[:, :5]
        rows.append({"completion_pct": lv, "n": len(y),
                     "top1_acc": float((order[:, 0] == y).mean()),
                     "top5_acc": float((order == y[:, None]).any(1).mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- (2)
def simulate_ticks(predict_fn, ds: DrawingSet, indices, tick_ms: int = 500, min_ink: float = 8.0,
                   chunk: int = 4096) -> list[dict]:
    """Replay drawings; return, per drawing, the model's top-1 at every tick."""
    recs, unique = [], {}          # unique: (rec, sig) -> prefix, so unchanged prefixes are predicted once
    for r, i in enumerate(indices):
        d = ds.get(i)
        T, full = drawing_duration_ms(d), ink_length(d)
        ticks = []
        for k in range(1, max(1, int(np.ceil(T / tick_ms))) + 1):
            pre = prefix_by_time(d, k * tick_ms)
            if not pre:
                continue
            ink = ink_length(pre)
            if ink < min_ink:  # live app also waits for a minimum amount of ink
                continue
            sig = (len(pre), len(pre[-1]), float(pre[-1][-1, 0]), float(pre[-1][-1, 1]))
            unique.setdefault((r, sig), pre)
            ticks.append({"t_ms": k * tick_ms, "strokes": len(pre), "sig": sig,
                          "completion": min(1.0, ink / full) if full > 0 else 1.0})
        recs.append({"idx": int(i), "label": int(ds.labels[i]), "duration_ms": T, "ticks": ticks})

    keys = list(unique)
    top1, conf = {}, {}
    for s in range(0, len(keys), chunk):
        part = keys[s:s + chunk]
        probs = predict_fn([unique[k] for k in part])
        for k, p in zip(part, probs):
            top1[k], conf[k] = int(p.argmax()), float(p.max())
    for r, rec in enumerate(recs):
        for tk in rec["ticks"]:
            tk["pred"], tk["conf"] = top1[(r, tk["sig"])], conf[(r, tk["sig"])]
            del tk["sig"]
    return recs


def first_declaration(ticks: list[dict], threshold: float, stable: int):
    """Game rule (identical to frontend/src/lib/guessEngine.js): declare when the same
    label has confidence >= threshold on ``stable`` consecutive ticks."""
    run, last = 0, None
    for j, tk in enumerate(ticks):
        if tk["conf"] >= threshold:
            run = run + 1 if tk["pred"] == last else 1
            last = tk["pred"]
            if run >= stable:
                return j
        else:
            run, last = 0, None
    return None


def summarize_tfcg(recs: list[dict], thresholds, stable: int) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    rows = []
    for rec in recs:
        tk, y = rec["ticks"], rec["label"]
        fc = next((t for t in tk if t["pred"] == y), None)
        stable_ok = None  # earliest tick from which top-1 stays correct until the end
        for t in reversed(tk):
            if t["pred"] != y:
                break
            stable_ok = t
        rows.append({"idx": rec["idx"], "label": y, "duration_s": rec["duration_ms"] / 1000, "n_ticks": len(tk),
                     "tfcg_s": fc["t_ms"] / 1000 if fc else np.nan,
                     "strokes_at_first_correct": fc["strokes"] if fc else np.nan,
                     "completion_at_first_correct": fc["completion"] if fc else np.nan,
                     "stable_tfcg_s": stable_ok["t_ms"] / 1000 if stable_ok else np.nan})
    df = pd.DataFrame(rows)
    ok = df.dropna(subset=["tfcg_s"])
    summary = {
        "n_drawings": len(df),
        "ever_correct_rate": float(len(ok) / len(df)),
        "tfcg_seconds": {"mean": ok.tfcg_s.mean(), "median": ok.tfcg_s.median(), "p90": ok.tfcg_s.quantile(0.9)},
        "strokes_at_first_correct": {"mean": ok.strokes_at_first_correct.mean(), "median": ok.strokes_at_first_correct.median()},
        "completion_at_first_correct": {"mean": ok.completion_at_first_correct.mean(),
                                         "median": ok.completion_at_first_correct.median()},
        "stable_correct_rate": float(df.stable_tfcg_s.notna().mean()),
        "stable_tfcg_seconds_mean": float(df.stable_tfcg_s.mean()),
        "note": "tfcg stats are computed only over drawings that were EVER correct (see ever_correct_rate).",
    }
    trade = []
    for thr in thresholds:
        dec = [(rec, first_declaration(rec["ticks"], thr, stable)) for rec in recs]
        made = [(r, j) for r, j in dec if j is not None]
        right = [(r, r["ticks"][j]) for r, j in made if r["ticks"][j]["pred"] == r["label"]]
        trade.append({"threshold": thr, "stable_ticks": stable,
                      "declared_rate": len(made) / len(recs),
                      "precision_of_declared": len(right) / len(made) if made else np.nan,
                      "correct_declared_rate": len(right) / len(recs),
                      "mean_declare_time_s_correct": float(np.mean([t["t_ms"] for _, t in right]) / 1000) if right else np.nan,
                      "mean_completion_at_declare_correct": float(np.mean([t["completion"] for _, t in right])) if right else np.nan,
                      "mean_strokes_at_declare_correct": float(np.mean([t["strokes"] for _, t in right])) if right else np.nan})
    return df, json.loads(json.dumps(summary, default=float)), pd.DataFrame(trade)


# ----------------------------------------------------------------- plots
def make_plots(acc: pd.DataFrame, df: pd.DataFrame, trade: pd.DataFrame, out: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(acc.completion_pct, acc.top1_acc * 100, "o-", label="top-1")
    ax.plot(acc.completion_pct, acc.top5_acc * 100, "s--", label="top-5")
    ax.set(xlabel="drawing completion (% of final ink)", ylabel="accuracy (%)", title=f"{title}: accuracy vs completion")
    ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(out / "accuracy_by_completion.png", dpi=130); plt.close(fig)

    ok = df.tfcg_s.dropna().sort_values()
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.step(ok, np.arange(1, len(ok) + 1) / len(df) * 100, where="post")
    ax.set(xlabel="time since first stroke (s)", ylabel="% of drawings with a correct top-1 so far",
           title=f"{title}: Time-to-First-Correct-Guess", ylim=(0, 100))
    ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "tfcg_cdf.png", dpi=130); plt.close(fig)

    t = trade.dropna(subset=["mean_declare_time_s_correct"])
    if len(t):
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        ax.plot(t.mean_declare_time_s_correct, t.precision_of_declared * 100, "o-")
        for _, r in t.iterrows():
            ax.annotate(f"{r.threshold:.2f}", (r.mean_declare_time_s_correct, r.precision_of_declared * 100),
                        textcoords="offset points", xytext=(4, 4), fontsize=8)
        ax.set(xlabel="mean time to declare (s, correct guesses)", ylabel="precision of declared guesses (%)",
               title="Confidence threshold: speed vs reliability")
        ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(out / "threshold_tradeoff.png", dpi=130); plt.close(fig)


def run(predict_fn, ds, args, out: Path, title: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    acc_idx = stratified_indices(ds.labels, args.accuracy_drawings, args.seed)
    print(f"[1/2] accuracy at completion levels on {len(acc_idx)} drawings ...")
    acc = accuracy_at_levels(predict_fn, ds, acc_idx)
    acc.to_csv(out / "accuracy_by_completion.csv", index=False)
    print(acc.to_string(index=False))

    sim_idx = stratified_indices(ds.labels, args.max_drawings, args.seed)
    print(f"[2/2] TFCG simulation on {len(sim_idx)} drawings, tick = {args.tick_ms} ms ...")
    recs = simulate_ticks(predict_fn, ds, sim_idx, args.tick_ms, args.min_ink)
    df, summary, trade = summarize_tfcg(recs, args.thresholds, args.stable)
    df.to_csv(out / "tfcg_per_drawing.csv", index=False)
    trade.to_csv(out / "threshold_tradeoff.csv", index=False)
    (out / "tfcg_summary.json").write_text(json.dumps({"tick_ms": args.tick_ms, "min_ink": args.min_ink,
                                                       **summary}, indent=2))
    print(json.dumps(summary, indent=2))
    print(trade.to_string(index=False))
    make_plots(acc, df, trade, out, title)
    return {"accuracy": acc, "summary": summary, "trade": trade}


def add_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR / "processed")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--accuracy-drawings", type=int, default=None, help="subsample size (default: whole split)")
    ap.add_argument("--max-drawings", type=int, default=2000, help="drawings used for the TFCG replay")
    ap.add_argument("--tick-ms", type=int, default=500)
    ap.add_argument("--min-ink", type=float, default=8.0, help="min ink (0..255 frame units) before predicting")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 0.6, 0.7, 0.8, 0.9])
    ap.add_argument("--stable", type=int, default=2, help="consecutive ticks required to declare a guess")
    ap.add_argument("--seed", type=int, default=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=MODELS_DIR / "cnn.pt")
    ap.add_argument("--out", type=Path, default=None)
    add_args(ap)
    args = ap.parse_args()
    from sketchml.inference import load_predictor  # imported here: needs PyTorch

    predictor = load_predictor(args.model)
    ds = DrawingSet.load(args.data_dir / f"{args.split}.npz")
    out = args.out or Path("docs/results") / f"early_guess_{predictor.arch}"
    run(predictor.predict_proba, ds, args, out, predictor.arch.upper())
    print("Results written to", out)


if __name__ == "__main__":
    main()
