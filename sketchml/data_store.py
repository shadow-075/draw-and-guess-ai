"""Compact on-disk container for variable-length stroke data.

One .npz per split with four arrays:
  pts     (P, 4) int32  [x, y, t_ms, stroke_index]   x,y in 0..255
  offsets (N+1,) int64  drawing i = pts[offsets[i]:offsets[i+1]]
  labels  (N,)  int16   class index
  keys    (N,)  str     Quick, Draw! key_id (used to prove splits are disjoint)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


class DrawingSet:
    def __init__(self, pts, offsets, labels, keys):
        self.pts, self.offsets, self.labels, self.keys = pts, offsets, labels, keys

    def __len__(self) -> int:
        return len(self.labels)

    def get(self, i: int) -> list[np.ndarray]:
        """Drawing i as a list of float32 (n, 3) arrays [x, y, t_ms]."""
        block = self.pts[self.offsets[i]:self.offsets[i + 1]]
        cut = np.flatnonzero(np.diff(block[:, 3])) + 1
        return [b[:, :3].astype(np.float32) for b in np.split(block, cut)]

    @classmethod
    def from_drawings(cls, drawings: list[np.ndarray], labels, keys) -> "DrawingSet":
        lens = np.array([len(d) for d in drawings], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(lens)])
        pts = np.concatenate(drawings).astype(np.int32) if drawings else np.zeros((0, 4), np.int32)
        return cls(pts, offsets, np.asarray(labels, np.int16), np.asarray(keys, dtype="U24"))

    def subset(self, idx) -> "DrawingSet":
        idx = np.asarray(idx)
        blocks = [self.pts[self.offsets[i]:self.offsets[i + 1]] for i in idx]
        return DrawingSet.from_drawings(blocks, self.labels[idx], self.keys[idx])

    def save(self, path: Path) -> None:
        np.savez_compressed(path, pts=self.pts, offsets=self.offsets, labels=self.labels, keys=self.keys)

    @classmethod
    def load(cls, path: Path) -> "DrawingSet":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run the dataset scripts first "
                "(python -m dataset.download_quickdraw && python -m dataset.preprocess)."
            )
        z = np.load(path, allow_pickle=False)
        return cls(z["pts"], z["offsets"], z["labels"], z["keys"])
