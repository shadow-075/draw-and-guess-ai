"""Model loading + prediction for both architectures behind one tiny interface.

    predictor = load_predictor("models/cnn.pt")
    predictor.predict(strokes, k=5)          # -> [{"label": ..., "confidence": ...}, ...]
    predictor.predict_proba(list_of_drawings) # -> (N, C) numpy probabilities
"""
from __future__ import annotations

import numpy as np
import torch

from .models.cnn import SketchCNN
from .models.lstm import StrokeLSTM
from .strokes import render_batch, strokes_to_sequence


class _Predictor:
    arch = "base"

    def predict(self, strokes, k: int = 5) -> list[dict]:
        p = self.predict_proba([strokes])[0]
        k = min(k, len(p))
        top = np.argsort(-p)[:k]
        return [{"label": self.classes[i], "confidence": round(float(p[i]), 4)} for i in top]


class CNNPredictor(_Predictor):
    arch = "cnn"

    def __init__(self, ck: dict, device: str = "cpu"):
        self.classes = ck["classes"]
        self.img_size = ck["img_size"]
        self.device = device
        self.model = SketchCNN(len(self.classes), **ck["model_args"])
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(device).eval()

    def to_tensor(self, drawings) -> torch.Tensor:
        imgs = render_batch(drawings, self.img_size)               # (N, S, S) uint8
        return torch.from_numpy(imgs).float().div_(255.0).unsqueeze(1).to(self.device)

    @torch.inference_mode()
    def predict_proba(self, drawings, batch_size: int = 512) -> np.ndarray:
        out = []
        for i in range(0, len(drawings), batch_size):
            x = self.to_tensor(drawings[i:i + batch_size])
            out.append(torch.softmax(self.model(x), dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.classes)), np.float32)


class LSTMPredictor(_Predictor):
    arch = "lstm"

    def __init__(self, ck: dict, device: str = "cpu"):
        self.classes = ck["classes"]
        self.device = device
        self.model = StrokeLSTM(len(self.classes), **ck["model_args"])
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(device).eval()

    @torch.inference_mode()
    def predict_proba(self, drawings, batch_size: int = 256) -> np.ndarray:
        out = []
        for i in range(0, len(drawings), batch_size):
            seqs = [strokes_to_sequence(d) for d in drawings[i:i + batch_size]]
            lengths = torch.tensor([len(s) for s in seqs])
            x = np.zeros((len(seqs), int(lengths.max()), 5), np.float32)
            for j, s in enumerate(seqs):
                x[j, :len(s)] = s
            logits = self.model(torch.from_numpy(x).to(self.device), lengths)
            out.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.classes)), np.float32)


def load_predictor(path, device: str = "cpu") -> _Predictor:
    try:
        ck = torch.load(path, map_location=device, weights_only=True)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Model file '{path}' not found. Train one first: python -m training.train_cnn"
        ) from None
    cls = {"cnn": CNNPredictor, "lstm": LSTMPredictor}[ck.get("arch", "cnn")]
    return cls(ck, device)
