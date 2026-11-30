"""Training, evaluation, and plotting utilities for Lab03 CNN experiments."""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch (CPU & CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id: int) -> None:
    """Ensure deterministic NumPy/Python RNG state inside DataLoader workers."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int = 42) -> torch.Generator:
    """Create a seeded PyTorch Generator for deterministic DataLoader shuffling."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g


@dataclass
class TrainHistory:
    """Tracks per-epoch and per-iteration metrics during training."""

    train_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    iter_steps: list[int] = field(default_factory=list)
    iter_loss: list[float] = field(default_factory=list)
    iter_acc: list[float] = field(default_factory=list)
    val_iter_steps: list[int] = field(default_factory=list)
    best_epoch: int = 0
    best_val_acc: float = 0.0
    elapsed_seconds: float = 0.0


@torch.no_grad()
def _eval_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate model on a DataLoader, returning (loss, acc, y_true, y_pred, probs)."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)

        bs = y.size(0)
        total_loss += loss.item() * bs
        total_samples += bs
        all_targets.append(y.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    probs_arr = np.concatenate(all_probs)
    avg_loss = total_loss / max(total_samples, 1)
    acc = float((y_true == y_pred).mean())
    return avg_loss, acc, y_true, y_pred, probs_arr


def train_and_validate(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    device: torch.device | None = None,
    checkpoint_path: str | Path | None = None,
    verbose: bool = True,
) -> tuple[nn.Module, TrainHistory]:
    """Train model and keep the checkpoint with highest validation accuracy."""
    if device is None:
        device = torch.device("cpu")
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    history = TrainHistory()

    best_state = copy.deepcopy(model.state_dict())
    best_val_acc = -1.0
    global_iter = 0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            bs = y.size(0)
            preds = logits.argmax(dim=1)
            correct = int((preds == y).sum().item())
            running_loss += loss.item() * bs
            running_correct += correct
            running_total += bs

            global_iter += 1
            history.iter_steps.append(global_iter)
            history.iter_loss.append(float(loss.item()))
            history.iter_acc.append(correct / bs)

        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / max(running_total, 1)
        train_acc = running_correct / max(running_total, 1)
        val_loss, val_acc, _, _, _ = _eval_loader(model, val_loader, criterion, device)

        history.train_loss.append(train_loss)
        history.train_acc.append(train_acc)
        history.val_loss.append(val_loss)
        history.val_acc.append(val_acc)
        history.val_iter_steps.append(global_iter)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            history.best_val_acc = val_acc
            history.best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if verbose:
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | lr={lr:.5f} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc*100:.2f}% | "
                f"val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}%"
            )

    history.elapsed_seconds = time.time() - t0
    model.load_state_dict(best_state)
    if checkpoint_path is not None:
        cp = Path(checkpoint_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, cp)
    return model, history


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    class_names: Sequence[str],
    device: torch.device | None = None,
) -> dict:
    """Compute accuracy, P, R, F1 (macro & per-class), and confusion matrix."""
    if device is None:
        device = torch.device("cpu")
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    loss, acc, y_true, y_pred, probs = _eval_loader(model, loader, criterion, device)

    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_cls, r_cls, f1_cls, support_cls = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=list(range(len(class_names))), zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    report_str = classification_report(
        y_true, y_pred, target_names=list(class_names), digits=4, zero_division=0
    )

    per_class = {}
    for idx, name in enumerate(class_names):
        per_class[name] = {
            "precision": float(p_cls[idx]),
            "recall": float(r_cls[idx]),
            "f1": float(f1_cls[idx]),
            "support": int(support_cls[idx]),
        }

    return {
        "loss": float(loss),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f1_macro),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_str,
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs,
    }


def plot_training_curves(
    history: TrainHistory,
    title: str,
    save_path: str | Path,
) -> None:
    """Plot Accuracy (%) and Loss curves per epoch (and smoothed iterations)."""
    epochs = np.arange(1, len(history.train_acc) + 1)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 6.5), sharex=True)

    ax1.plot(
        epochs,
        [a * 100 for a in history.train_acc],
        "o-",
        label="Training Accuracy",
        color="#1f77b4",
    )
    ax1.plot(
        epochs,
        [a * 100 for a in history.val_acc],
        "s--",
        label="Validation Accuracy",
        color="#111111",
    )
    ax1.axvline(
        history.best_epoch,
        color="#2ca02c",
        linestyle=":",
        alpha=0.8,
        label=f"Best Val ({history.best_val_acc*100:.2f}% @ ep {history.best_epoch})",
    )
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 105)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right")
    ax1.set_title(title)

    ax2.plot(
        epochs, history.train_loss, "o-", label="Training Loss", color="#d62728"
    )
    ax2.plot(
        epochs, history.val_loss, "s--", label="Validation Loss", color="#111111"
    )
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Cross-Entropy Loss")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray | list[list[int]],
    class_names: Sequence[str],
    title: str,
    save_path: str | Path,
) -> None:
    """Save an annotated confusion matrix plot."""
    cm_arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
    )
    ax.set_title(title, fontsize=10.5, pad=10)

    thresh = cm_arr.max() / 2.0 if cm_arr.size else 0.0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            pct = 100.0 * cm_arr[i, j] / max(cm_arr[i].sum(), 1)
            ax.text(
                j,
                i,
                f"{cm_arr[i, j]}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color="white" if cm_arr[i, j] > thresh else "black",
                fontsize=10,
            )

    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
