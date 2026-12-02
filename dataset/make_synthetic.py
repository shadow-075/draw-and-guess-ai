"""Generate a tiny FAKE dataset in the Quick, Draw! raw ndjson format.

*** SMOKE TEST ONLY. ***  Use it to check that your install works end-to-end in
a couple of minutes (preprocess -> train -> evaluate -> backend). Metrics from
this data say NOTHING about real sketch recognition and must never be reported.

    python -m dataset.make_synthetic
    python -m dataset.preprocess --raw-dir data/synthetic/raw --out-dir data/synthetic/processed --class-names circle,square,triangle,cross,zigzag,line
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sketchml.config import DATA_DIR

SHAPES = ["circle", "square", "triangle", "cross", "zigzag", "line"]


def poly(shape: str, rng) -> list[np.ndarray]:
    """Return strokes (list of (n,2) arrays) for a noisy version of the shape."""
    n = 40
    if shape == "circle":
        a = np.linspace(0, 2 * np.pi * rng.uniform(0.95, 1.05), n)
        return [np.c_[np.cos(a), np.sin(a)]]
    if shape == "square":
        c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]], float)
        return [c]
    if shape == "triangle":
        return [np.array([[-1, 1], [0, -1], [1, 1], [-1, 1]], float)]
    if shape == "cross":
        return [np.array([[-1, -1], [1, 1]], float), np.array([[-1, 1], [1, -1]], float)]
    if shape == "zigzag":
        return [np.array([[-1, 0], [-.5, -1], [0, 1], [.5, -1], [1, 0]], float)]
    return [np.array([[-1, 0], [1, 0]], float)]


def densify(s: np.ndarray, per_seg: int = 10) -> np.ndarray:
    pts = [np.linspace(a, b, per_seg, endpoint=False) for a, b in zip(s[:-1], s[1:])]
    return np.vstack(pts + [s[-1:]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=600)
    ap.add_argument("--out-dir", type=Path, default=DATA_DIR / "synthetic" / "raw")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    key = 10**15
    for si, shape in enumerate(SHAPES):
        n = int(args.per_class * (0.5 if si == 5 else 1.0))  # deliberately imbalanced
        with (args.out_dir / f"{shape}.ndjson").open("w") as f:
            for _ in range(n):
                scale, ang = rng.uniform(40, 400), rng.uniform(-0.3, 0.3)
                R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
                t, strokes = 0.0, []
                for s in poly(shape, rng):
                    d = densify(s) @ R.T * scale + rng.normal(0, scale * 0.02, (1, 2)) + rng.uniform(0, 500, 2)
                    d += rng.normal(0, scale * 0.01, d.shape)
                    ts = t + np.cumsum(rng.uniform(8, 25, len(d)))
                    t = ts[-1] + rng.uniform(100, 600)  # pause between strokes
                    strokes.append([d[:, 0].round().tolist(), d[:, 1].round().tolist(), ts.round().tolist()])
                key += 1
                f.write(json.dumps({"word": shape, "recognized": True, "key_id": str(key), "drawing": strokes}) + "\n")
    print(f"Wrote synthetic data to {args.out_dir}")


if __name__ == "__main__":
    main()
