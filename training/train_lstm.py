"""EXPERIMENTAL: train the stroke-sequence LSTM.   python -m training.train_lstm --epochs 15

Same data, same splits, same prefix augmentation as the CNN so the two models
can be compared fairly (see evaluation/compare_models.py)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from sketchml.config import DATA_DIR, MODELS_DIR
from sketchml.data_store import DrawingSet
from sketchml.models.lstm import StrokeLSTM
from training.common import (class_weights, pick_device, plot_history, run_training, set_seed, write_classes)
from training.datasets import SketchSeqDataset, seq_collate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR / "processed")
    ap.add_argument("--model-path", type=Path, default=MODELS_DIR / "lstm.pt")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--p-full", type=float, default=0.3)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = pick_device(args.device)
    classes = json.loads((args.data_dir / "classes.json").read_text())["classes"]
    train = DrawingSet.load(args.data_dir / "train.npz")
    val = DrawingSet.load(args.data_dir / "val.npz")
    if args.max_train and args.max_train < len(train):
        train = train.subset(np.random.default_rng(args.seed).permutation(len(train))[:args.max_train])
    print(f"{len(classes)} classes | train {len(train)} | val {len(val)} | device {device}")

    criterion = nn.CrossEntropyLoss(weight=class_weights(train.labels, len(classes)).to(device),
                                    label_smoothing=args.label_smoothing)
    train_dl = DataLoader(SketchSeqDataset(train, mode="train", p_full=args.p_full), batch_size=args.batch_size,
                          shuffle=True, num_workers=args.workers, drop_last=True, collate_fn=seq_collate,
                          persistent_workers=args.workers > 0)
    val_dl = DataLoader(SketchSeqDataset(val, mode="eval"), batch_size=512, num_workers=args.workers,
                        collate_fn=seq_collate)

    model_args = {"in_dim": 5, "hidden": args.hidden, "layers": args.layers, "dropout": args.dropout}
    model = StrokeLSTM(len(classes), **model_args).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    args.model_path.parent.mkdir(parents=True, exist_ok=True)

    def save(m, epoch, val_metrics):
        torch.save({"arch": "lstm", "state_dict": m.state_dict(), "classes": classes, "img_size": 0,
                    "model_args": model_args, "epoch": epoch, "val": val_metrics}, args.model_path)
        write_classes(args.model_path, classes)

    history = run_training(model, train_dl, val_dl, criterion, nn.CrossEntropyLoss(), epochs=args.epochs,
                           lr=args.lr, weight_decay=args.weight_decay, device=device, patience=args.patience,
                           save_fn=save, history_path=args.model_path.with_suffix(".history.json"))
    plot_history(history, args.model_path.with_suffix(".curves.png"))
    print(f"Best LSTM saved to {args.model_path}. Compare: python -m evaluation.compare_models")


if __name__ == "__main__":
    main()
