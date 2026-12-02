"""EXPERIMENTAL stroke-sequence model: unidirectional LSTM over (x, y, dx, dy, pen_lift).

Unidirectional on purpose: a causal model reads a drawing the way it is drawn,
so a half-finished drawing is simply a shorter sequence."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class StrokeLSTM(nn.Module):
    def __init__(self, num_classes: int, in_dim: int = 5, hidden: int = 128, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(inplace=True))
        self.lstm = nn.LSTM(64, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        packed = pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hn, _) = self.lstm(packed)   # hn: (layers, B, hidden), in original batch order
        return self.head(hn[-1])         # hidden state after the LAST real point
