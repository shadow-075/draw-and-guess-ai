from __future__ import annotations

import numpy as np


def stratified_indices(labels: np.ndarray, n: int | None, seed: int = 0) -> np.ndarray:
    """Up to ``n`` indices, an equal number per class (all of them if n is None/too big)."""
    if n is None or n >= len(labels):
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    per = int(np.ceil(n / len(classes)))
    picked = []
    for c in classes:
        idx = np.flatnonzero(labels == c)
        picked.append(rng.permutation(idx)[:per])
    return np.sort(np.concatenate(picked))
