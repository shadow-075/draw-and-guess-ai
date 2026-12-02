"""Raw Quick, Draw! ndjson  ->  train/val/test DrawingSets.

Steps per drawing: keep recognized -> fit to 0..255 -> RDP simplify (eps=2) ->
store [x, y, t_ms, stroke_idx]. Then: de-duplicate by key_id, STRATIFIED split
per class (80/10/10), save.

Leakage control
  * the split is done once, on whole drawings, before any augmentation;
  * duplicates (same key_id) are dropped globally so a drawing can't be in two splits;
  * the script verifies the three key sets are disjoint and aborts otherwise;
  * class weights are computed from the TRAIN split only (see training/train_cnn.py).

    python -m dataset.preprocess --num-classes 50
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from sketchml.config import DATA_DIR, get_class_list
from sketchml.data_store import DrawingSet
from sketchml.strokes import fit_to_frame, simplify_strokes


def parse_class(args) -> list[tuple[str, np.ndarray]]:
    path, max_n = args
    out = []
    with open(path, "rb") as f:
        for line in f:
            if len(out) >= max_n:
                break
            obj = json.loads(line)
            if not obj.get("recognized", True):
                continue
            strokes = []
            for st in obj["drawing"]:
                if len(st) < 3 or len(st[0]) == 0:
                    continue  # [xs, ys, ts] expected
                strokes.append(np.stack([st[0], st[1], st[2]], axis=1).astype(np.float32))
            if not strokes:
                continue
            t0 = min(float(s[:, 2].min()) for s in strokes)
            for s in strokes:
                s[:, 2] -= t0                           # t = 0 at the first point
            xy_only = fit_to_frame([s[:, :2] for s in strokes], 255.0)
            fitted = []
            for s, f2 in zip(strokes, xy_only):
                s = s.copy()
                s[:, :2] = f2
                fitted.append(s)
            simp = [s for s in simplify_strokes(fitted, 2.0) if len(s) > 0]
            if sum(len(s) for s in simp) < 3:
                continue  # blank / degenerate drawing
            rows = np.concatenate(
                [np.column_stack([np.rint(s[:, :2]), s[:, 2:3], np.full(len(s), j)]) for j, s in enumerate(simp)]
            ).astype(np.int32)
            out.append((str(obj["key_id"]), rows))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--num-classes", type=int, default=50)
    ap.add_argument("--class-names", type=str, default=None)
    ap.add_argument("--raw-dir", type=Path, default=DATA_DIR / "raw")
    ap.add_argument("--out-dir", type=Path, default=DATA_DIR / "processed")
    ap.add_argument("--max-per-class", type=int, default=10**9, help="cap per class (useful for fast experiments)")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    names = get_class_list(args.num_classes, args.class_names.split(",") if args.class_names else None)
    files = []
    for n in names:
        p = args.raw_dir / f"{n}.ndjson"
        if not p.exists():
            raise SystemExit(f"Missing {p}. Run: python -m dataset.download_quickdraw (same --num-classes).")
        files.append((p, args.max_per_class))

    print(f"Parsing {len(names)} classes with {args.workers} workers ...")
    with Pool(args.workers) as pool:
        per_class = pool.map(parse_class, files)

    rng = np.random.default_rng(args.seed)
    seen: set[str] = set()
    splits = {k: ([], [], []) for k in ("train", "val", "test")}  # drawings, labels, keys
    counts = {}
    for ci, (name, items) in enumerate(zip(names, per_class)):
        items = [(k, r) for k, r in items if not (k in seen or seen.add(k))]  # global de-dup
        order = rng.permutation(len(items))
        n_test, n_val = int(len(items) * args.test_frac), int(len(items) * args.val_frac)
        bounds = {"test": order[:n_test], "val": order[n_test:n_test + n_val], "train": order[n_test + n_val:]}
        counts[name] = {k: int(len(v)) for k, v in bounds.items()}
        for split, idxs in bounds.items():
            for i in idxs:
                splits[split][0].append(items[i][1])
                splits[split][1].append(ci)
                splits[split][2].append(items[i][0])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sets = {}
    for split, (drawings, labels, keys) in splits.items():
        order = rng.permutation(len(labels))  # shuffle so classes are interleaved
        ds = DrawingSet.from_drawings([drawings[i] for i in order], np.array(labels)[order], np.array(keys)[order])
        ds.save(args.out_dir / f"{split}.npz")
        sets[split] = ds
        print(f"  {split:<5} {len(ds):>8} drawings")

    # --- leakage check -------------------------------------------------
    k = {s: set(d.keys.tolist()) for s, d in sets.items()}
    assert not (k["train"] & k["val"] or k["train"] & k["test"] or k["val"] & k["test"]), "SPLIT LEAKAGE!"
    print("Leakage check passed: train/val/test key_id sets are disjoint.")

    (args.out_dir / "classes.json").write_text(json.dumps({"classes": names}, indent=2))
    (args.out_dir / "split_summary.json").write_text(json.dumps(counts, indent=2))
    tr = np.array([c["train"] for c in counts.values()])
    print(f"Train drawings per class: min={tr.min()} max={tr.max()} (imbalance ratio {tr.max() / max(tr.min(), 1):.2f})")
    print("Saved to", args.out_dir)


if __name__ == "__main__":
    main()
