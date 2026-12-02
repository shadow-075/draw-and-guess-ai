"""Training loop shared by the CNN and the LSTM."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch import nn


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def class_weights(train_labels: np.ndarray, num_classes: int) -> torch.Tensor:
    """'balanced' weights = N / (C * count_c), computed on the TRAIN split only."""
    w = compute_class_weight("balanced", classes=np.arange(num_classes), y=train_labels)
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> dict:
    model.eval()
    n = loss_sum = top1 = top5 = 0
    for *inputs, y in loader:
        inputs = [t.to(device) for t in inputs]
        y = y.to(device)
        logits = model(*inputs)
        loss_sum += criterion(logits, y).item() * len(y)
        k = min(5, logits.shape[1])
        topk = logits.topk(k, dim=1).indices
        top1 += (topk[:, 0] == y).sum().item()
        top5 += (topk == y[:, None]).any(1).sum().item()
        n += len(y)
    return {"loss": loss_sum / n, "top1": top1 / n, "top5": top5 / n}


def run_training(model, train_loader, val_loader, criterion, val_criterion, *, epochs, lr, weight_decay,
                 device, patience, save_fn, history_path: Path) -> list[dict]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * len(train_loader), pct_start=0.2)
    best, bad, history = -1.0, 0, []
    for ep in range(1, epochs + 1):
        model.train()
        t0, n, loss_sum, correct = time.time(), 0, 0.0, 0
        for *inputs, y in train_loader:
            inputs = [t.to(device) for t in inputs]
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(*inputs)
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            n += len(y)
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
        val = evaluate(model, val_loader, val_criterion, device)
        row = {"epoch": ep, "train_loss": loss_sum / n, "train_top1": correct / n,
               "val_loss": val["loss"], "val_top1": val["top1"], "val_top5": val["top5"],
               "seconds": round(time.time() - t0, 1)}
        history.append(row)
        print(f"epoch {ep:>2}/{epochs}  train loss {row['train_loss']:.3f} acc {row['train_top1']:.3f} | "
              f"val loss {row['val_loss']:.3f} top1 {row['val_top1']:.3f} top5 {row['val_top5']:.3f} | {row['seconds']}s")
        if val["top1"] > best:
            best, bad = val["top1"], 0
            save_fn(model, ep, val)
            print("  saved new best model")
        else:
            bad += 1
            if bad >= patience:
                print(f"Early stopping: no val improvement for {patience} epochs.")
                break
    history_path.write_text(json.dumps(history, indent=2))
    return history


def plot_history(history: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="val")
    ax[0].set(title="Loss", xlabel="epoch")
    ax[0].legend()
    ax[1].plot(ep, [h["train_top1"] for h in history], label="train top-1")
    ax[1].plot(ep, [h["val_top1"] for h in history], label="val top-1 (mixed completion)")
    ax[1].plot(ep, [h["val_top5"] for h in history], label="val top-5")
    ax[1].set(title="Accuracy", xlabel="epoch")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_classes(model_path: Path, classes: list[str]) -> None:
    model_path.with_suffix(".classes.json").write_text(json.dumps({"classes": classes}, indent=2))
