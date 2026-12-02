"""PyTorch Datasets that turn stored drawings into model inputs ON THE FLY.

Why on the fly? Prefix augmentation: in training every drawing is shown at a
random completion level, so the model learns to recognise unfinished doodles.
That is what makes "guess early" possible; a model trained only on finished
drawings usually predicts garbage on the first strokes.

Validation/test use a DETERMINISTIC cycle of completion levels so metrics are
reproducible and comparable between runs.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from sketchml.data_store import DrawingSet
from sketchml.strokes import prefix_by_ink, render, strokes_to_sequence


class _Base(Dataset):
    def __init__(self, ds: DrawingSet, mode: str = "train", p_full: float = 0.3,
                 min_frac: float = 0.1, eval_fracs=(0.3, 0.5, 0.7, 1.0)):
        assert mode in ("train", "eval")
        self.ds, self.mode, self.p_full, self.min_frac, self.eval_fracs = ds, mode, p_full, min_frac, eval_fracs
        self._rng = None

    def __len__(self) -> int:
        return len(self.ds)

    def _frac(self, i: int) -> float:
        if self.mode == "eval":
            return self.eval_fracs[i % len(self.eval_fracs)]
        if self._rng is None:  # lazily seeded per DataLoader worker
            self._rng = np.random.default_rng(torch.initial_seed() % (2**32))
        if self._rng.random() < self.p_full:
            return 1.0
        return float(self._rng.uniform(self.min_frac, 1.0))

    def _strokes(self, i: int):
        return prefix_by_ink(self.ds.get(i), self._frac(i))


class SketchImageDataset(_Base):
    def __init__(self, ds, img_size: int = 32, **kw):
        super().__init__(ds, **kw)
        self.img_size = img_size

    def __getitem__(self, i: int):
        img = render(self._strokes(i), self.img_size)
        x = torch.from_numpy(img).float().div_(255.0).unsqueeze(0)  # (1, S, S) in [0, 1]
        return x, int(self.ds.labels[i])


class SketchSeqDataset(_Base):
    def __getitem__(self, i: int):
        seq = torch.from_numpy(strokes_to_sequence(self._strokes(i)))
        return seq, int(self.ds.labels[i])


def seq_collate(batch):
    """Pad variable-length sequences -> (x[B, L, 5], lengths[B], y[B])."""
    seqs, ys = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs])
    x = torch.zeros(len(seqs), int(lengths.max()), seqs[0].shape[1])
    for i, s in enumerate(seqs):
        x[i, :len(s)] = s
    return x, lengths, torch.tensor(ys)
