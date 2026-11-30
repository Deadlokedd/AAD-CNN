"""Step 4: Detailed disjoint test evaluation, age-group analysis, and summary plots."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from src.datasets import (
    GENDER_LABELS,
    FaceImageDataset,
    FaceRecord,
    build_benchmark_splits,
    compute_sha256,
    make_face_transforms,
    stratified_split_records,
    verify_disjoint_splits,
)
from src.engine import evaluate_model, plot_confusion_matrix
from src.models import FastDeepGenderCNN

CLASS_NAMES = ["Men", "Women"]


def plot_full_progression(pre_res: list[dict], utk_res: list[dict], save_path: Path) -> None:
    """Create a unified chart comparing all gender experiments across dataset scales."""
    rows = []
    for r in pre_res:
        rows.append(
            {
                "label": r["name"].replace("02", "2") + "\n(441 train)",
                "train": r["final_train_acc"] * 100,
                "faces_test": r["faces_test_metrics"]["accuracy"] * 100,
                "utk_test": r["utk_test_metrics"]["accuracy"] * 100,
            }
        )
    for r in utk_res:
        tag = "4k train" if r["train_samples"] == 4000 else f"{r['train_samples']//1000}k train"
        rows.append(
            {
                "label": r["name"].replace("03", "3") + f"\n({tag})",
                "train": r["final_train_acc"] * 100,
                "faces_test": r["faces_test_metrics"]["accuracy"] * 100,
                "utk_test": r["utk_test_metrics"]["accuracy"] * 100,
            }
        )

    x = np.arange(len(rows))
    w = 0.25
    fig, ax = plt.subplots(figsize=(13, 5.8))
    b1 = ax.bar(x - w, [r["train"] for r in rows], w, label="Final Train Acc", color="#4c78a8")
    b2 = ax.bar(x, [r["faces_test"] for r in rows], w, label="Disjoint Test Acc (Faces 18-21)", color="#54a24b")
    b3 = ax.bar(x + w, [r["utk_test"] for r in rows], w, label="Disjoint Test Acc (UTKFace all ages)", color="#f58518")

    ax.axhline(91.0, color="#d62728", linestyle="--", linewidth=1.4, label="91% Target (Lab03)")
    for bars in (b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([r["label"] for r in rows], rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(50, 106)
    ax.set_title("Gender Classification Progression: Architecture Optimization & Dataset Scaling")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_age_breakdown(
    records: list[FaceRecord], y_true: np.ndarray, y_pred: np.ndarray, save_path: Path
) -> dict[str, dict]:
    """Evaluate accuracy & macro F1 across age buckets on UTKFace disjoint test set."""
    buckets = [
        ("0-5 (Infants)", 0, 5),
        ("6-17 (Youth)", 6, 17),
        ("18-30 (Young Adult)", 18, 30),
        ("31-60 (Adult)", 31, 60),
        ("61+ (Senior)", 61, 120),
    ]
    ages = np.array([r.age for r in records])
    summary: dict[str, dict] = {}
    labels = []
    accs = []
    counts = []
    for name, lo, hi in buckets:
        mask = (ages >= lo) & (ages <= hi)
        n = int(mask.sum())
        acc = float((y_true[mask] == y_pred[mask]).mean()) if n > 0 else 0.0
        summary[name] = {"count": n, "accuracy": acc}
        labels.append(f"{name}\n(n={n})")
        accs.append(acc * 100)
        counts.append(n)

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    bars = ax.bar(labels, accs, color="#4c78a8", width=0.55)
    ax.axhline(91.0, color="#d62728", linestyle="--", linewidth=1.2, label="91% Target")
    for bar, acc in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            acc + 1.0,
            f"{acc:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_ylim(50, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Disjoint UTKFace Test Accuracy by Age Group (Best Model)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return summary


def plot_sample_predictions(
    records: list[FaceRecord],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    save_path: Path,
) -> None:
    """Plot 10 correct and 10 misclassified disjoint test samples."""
    correct_idx = np.where(y_true == y_pred)[0]
    wrong_idx = np.where(y_true != y_pred)[0]

    rng = np.random.default_rng(42)
    chosen_correct = rng.choice(correct_idx, size=min(10, len(correct_idx)), replace=False)
    chosen_wrong = rng.choice(wrong_idx, size=min(10, len(wrong_idx)), replace=False)
    chosen = list(chosen_correct) + list(chosen_wrong)

    fig, axes = plt.subplots(4, 5, figsize=(12, 10))
    for ax, idx in zip(axes.flat, chosen):
        rec = records[int(idx)]
        with Image.open(rec.path) as img:
            ax.imshow(img.convert("RGB"))
        t_lbl = GENDER_LABELS[int(y_true[idx])]
        p_lbl = GENDER_LABELS[int(y_pred[idx])]
        conf = probs[idx, int(y_pred[idx])] * 100
        ok = y_true[idx] == y_pred[idx]
        color = "#1b7837" if ok else "#b2182b"
        ax.set_title(
            f"Pred: {p_lbl} ({conf:.0f}%)\nTrue: {t_lbl} (age {rec.age})",
            fontsize=8.5,
            color=color,
        )
        ax.axis("off")

    fig.suptitle(
        "Disjoint UTKFace Test Samples: Top 2 Rows Correct | Bottom 2 Rows Misclassified",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent
    out_dir = root / "outputs"
    pre_res = json.loads((out_dir / "preselected" / "02_preselected_results.json").read_text())
    utk_res = json.loads((out_dir / "utkface" / "03_utkface_results.json").read_text())

    plot_full_progression(pre_res, utk_res, out_dir / "all_experiments_comparison.png")

    ckpt_path = out_dir / "utkface" / "checkpoints" / "03c_fastdeep_full_19k.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Best checkpoint not found: {ckpt_path}")

    splits = build_benchmark_splits(
        root / "files" / "Lab03-(Faces)" / "Faces",
        root / "files" / "Lab03-(UTKFace)" / "UTKFace",
        seed=42,
    )
    eval_tf = make_face_transforms(200, augment=False)
    faces_test_loader = DataLoader(
        FaceImageDataset(splits["faces_test"], eval_tf), batch_size=64, shuffle=False, num_workers=2
    )
    utk_test_loader = DataLoader(
        FaceImageDataset(splits["utk_test"], eval_tf), batch_size=64, shuffle=False, num_workers=3
    )

    model = FastDeepGenderCNN(num_classes=2, start_filters=16, hidden_dim=128, dropout=0.25)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))

    faces_eval = evaluate_model(model, faces_test_loader, CLASS_NAMES)
    utk_eval = evaluate_model(model, utk_test_loader, CLASS_NAMES)

    # Also evaluate on strictly SHA256-disjoint test subsets (removing exact byte-identical
    # files that appear in UTKFace under different filenames)
    faces_train_names = {r.filename for r in splits["faces_train"]}
    utk_only_pool = [r for r in splits["utk_pool"] if r.filename not in faces_train_names]
    utk_train_extra, utk_val = stratified_split_records(utk_only_pool, test_size=2000, seed=42)
    train_val_records = (
        splits["faces_train"] + splits["faces_val"] + utk_train_extra + utk_val
    )
    excluded_hashes = {compute_sha256(r.path) for r in train_val_records}
    clean_faces_test = [
        r for r in splits["faces_test"] if compute_sha256(r.path) not in excluded_hashes
    ]
    clean_faces_hashes = {compute_sha256(r.path) for r in clean_faces_test}
    clean_utk_test = [
        r
        for r in splits["utk_test"]
        if compute_sha256(r.path) not in (excluded_hashes | clean_faces_hashes)
    ]
    overlaps = verify_disjoint_splits(
        {
            "train_val": train_val_records,
            "clean_faces_test": clean_faces_test,
            "clean_utk_test": clean_utk_test,
        },
        check_hash=True,
    )
    assert not overlaps, f"Unexpected hash overlap in clean tests: {overlaps}"
    faces_clean_eval = evaluate_model(
        model,
        DataLoader(FaceImageDataset(clean_faces_test, eval_tf), batch_size=64, shuffle=False, num_workers=2),
        CLASS_NAMES,
    )
    utk_clean_eval = evaluate_model(
        model,
        DataLoader(FaceImageDataset(clean_utk_test, eval_tf), batch_size=64, shuffle=False, num_workers=3),
        CLASS_NAMES,
    )

    print("=== Final Best Model (03c_fastdeep_full_19k) Evaluation ===")
    print(f"Disjoint Faces Test (n={len(splits['faces_test'])}):")
    print(faces_eval["classification_report"])
    print(
        f"Hash-Disjoint Faces Test (n={len(clean_faces_test)}): "
        f"Acc={faces_clean_eval['accuracy']*100:.2f}%, F1={faces_clean_eval['f1_macro']:.4f}"
    )
    print(f"Disjoint UTKFace Test (n={len(splits['utk_test'])}):")
    print(utk_eval["classification_report"])
    print(
        f"Hash-Disjoint UTKFace Test (n={len(clean_utk_test)}): "
        f"Acc={utk_clean_eval['accuracy']*100:.2f}%, F1={utk_clean_eval['f1_macro']:.4f}"
    )

    age_summary = plot_age_breakdown(
        splits["utk_test"],
        utk_eval["y_true"],
        utk_eval["y_pred"],
        out_dir / "final_age_breakdown.png",
    )
    plot_sample_predictions(
        splits["utk_test"],
        utk_eval["y_true"],
        utk_eval["y_pred"],
        utk_eval["probs"],
        out_dir / "final_sample_predictions.png",
    )

    report_data = {
        "faces_test": {
            "accuracy": faces_eval["accuracy"],
            "precision_macro": faces_eval["precision_macro"],
            "recall_macro": faces_eval["recall_macro"],
            "f1_macro": faces_eval["f1_macro"],
            "per_class": faces_eval["per_class"],
            "confusion_matrix": faces_eval["confusion_matrix"],
        },
        "utk_test": {
            "accuracy": utk_eval["accuracy"],
            "precision_macro": utk_eval["precision_macro"],
            "recall_macro": utk_eval["recall_macro"],
            "f1_macro": utk_eval["f1_macro"],
            "per_class": utk_eval["per_class"],
            "confusion_matrix": utk_eval["confusion_matrix"],
        },
        "faces_test_hash_disjoint": {
            "count": len(clean_faces_test),
            "accuracy": faces_clean_eval["accuracy"],
            "precision_macro": faces_clean_eval["precision_macro"],
            "recall_macro": faces_clean_eval["recall_macro"],
            "f1_macro": faces_clean_eval["f1_macro"],
        },
        "utk_test_hash_disjoint": {
            "count": len(clean_utk_test),
            "accuracy": utk_clean_eval["accuracy"],
            "precision_macro": utk_clean_eval["precision_macro"],
            "recall_macro": utk_clean_eval["recall_macro"],
            "f1_macro": utk_clean_eval["f1_macro"],
        },
        "utk_test_by_age": age_summary,
    }
    plot_confusion_matrix(
        faces_eval["confusion_matrix"],
        CLASS_NAMES,
        f"Best Model - Faces Test (Acc={faces_eval['accuracy']*100:.2f}%)",
        out_dir / "utkface" / "03c_fastdeep_full_19k_cm_faces_test.png",
    )
    plot_confusion_matrix(
        utk_eval["confusion_matrix"],
        CLASS_NAMES,
        f"Best Model - UTKFace Test (Acc={utk_eval['accuracy']*100:.2f}%)",
        out_dir / "utkface" / "03c_fastdeep_full_19k_cm_utk_test.png",
    )
    (out_dir / "final_evaluation_summary.json").write_text(json.dumps(report_data, indent=2))
    print("Saved detailed evaluation artifacts to", out_dir)


if __name__ == "__main__":
    main()
