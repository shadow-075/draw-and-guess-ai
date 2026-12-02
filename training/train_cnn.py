"""Train the CNN.   python -m training.train_cnn --epochs 15

Number of classes is decided at preprocessing time (dataset.preprocess --num-classes);
training simply uses whatever is in --data-dir/classes.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from sketchml.config import DATA_DIR, IMG_SIZE, MODELS_DIR
from sketchml.data_store import DrawingSet
from sketchml.models.cnn import SketchCNN
from training.common import (class_weights, pick_device, plot_history, run_training, set_seed, write_classes)
from training.datasets import SketchImageDataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR / "processed")
    ap.add_argument("--model-path", type=Path, default=MODELS_DIR / "cnn.pt")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--width", type=int, default=32, help="channels of the first block (32 -> 64 -> 128)")
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--img-size", type=int, default=IMG_SIZE)
    ap.add_argument("--p-full", type=float, default=0.3, help="prob. of showing the COMPLETE drawing in training")
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-train", type=int, default=None, help="use only N training drawings (quick experiments)")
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

    weights = class_weights(train.labels, len(classes))
    print(f"class weights: min {weights.min():.2f} max {weights.max():.2f}")
    criterion = nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=args.label_smoothing)
    val_criterion = nn.CrossEntropyLoss()  # unweighted, no smoothing => comparable val loss

    train_dl = DataLoader(SketchImageDataset(train, args.img_size, mode="train", p_full=args.p_full),
                          batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                          drop_last=True, persistent_workers=args.workers > 0)
    val_dl = DataLoader(SketchImageDataset(val, args.img_size, mode="eval"),
                        batch_size=512, num_workers=args.workers)

    model_args = {"img_size": args.img_size, "width": args.width, "dropout": args.dropout}
    model = SketchCNN(len(classes), **model_args).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    args.model_path.parent.mkdir(parents=True, exist_ok=True)

    def save(m, epoch, val_metrics):
        torch.save({"arch": "cnn", "state_dict": m.state_dict(), "classes": classes, "img_size": args.img_size,
                    "model_args": model_args, "epoch": epoch, "val": val_metrics}, args.model_path)
        write_classes(args.model_path, classes)

    history = run_training(model, train_dl, val_dl, criterion, val_criterion, epochs=args.epochs, lr=args.lr,
                           weight_decay=args.weight_decay, device=device, patience=args.patience,
                           save_fn=save, history_path=args.model_path.with_suffix(".history.json"))
    plot_history(history, args.model_path.with_suffix(".curves.png"))
    print(f"Best model saved to {args.model_path}. Next: python -m evaluation.evaluate_cnn")


if __name__ == "__main__":
    main()
