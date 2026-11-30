"""Step 2: Gender classification experiments on preselected Lab03-(Faces) (737 images)."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from src.datasets import (
    FaceImageDataset,
    build_benchmark_splits,
    make_face_transforms,
)
from src.engine import (
    evaluate_model,
    plot_confusion_matrix,
    plot_training_curves,
    set_seed,
    train_and_validate,
)
from src.models import (
    BiggerKernelDecimationCNN,
    OptimizedGenderCNN,
    TemplateGenderCNN,
    count_parameters,
)

CLASS_NAMES = ["Men", "Women"]


def run_experiment(
    name: str,
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    faces_test_loader: DataLoader,
    utk_test_loader: DataLoader,
    epochs: int,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    out_dir: Path,
    title: str,
) -> dict:
    print(f"\n=== {name} | params={count_parameters(model):,} | epochs={epochs} ===")
    model, history = train_and_validate(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        optimizer=optimizer,
        scheduler=scheduler,
        checkpoint_path=out_dir / "checkpoints" / f"{name}.pt",
        verbose=True,
    )

    val_m = evaluate_model(model, val_loader, CLASS_NAMES)
    faces_test_m = evaluate_model(model, faces_test_loader, CLASS_NAMES)
    utk_test_m = evaluate_model(model, utk_test_loader, CLASS_NAMES)

    print(
        f"[{name}] Final Train Acc: {history.train_acc[-1]*100:.2f}% | "
        f"Best Val Acc: {history.best_val_acc*100:.2f}% (ep {history.best_epoch}) | "
        f"Faces Test Acc: {faces_test_m['accuracy']*100:.2f}% (F1={faces_test_m['f1_macro']:.4f}) | "
        f"UTK Test Acc: {utk_test_m['accuracy']*100:.2f}% (F1={utk_test_m['f1_macro']:.4f})"
    )

    plot_training_curves(history, title, out_dir / f"{name}_curves.png")
    plot_confusion_matrix(
        faces_test_m["confusion_matrix"],
        CLASS_NAMES,
        f"{name} - Faces Disjoint Test (Acc={faces_test_m['accuracy']*100:.2f}%)",
        out_dir / f"{name}_cm_faces_test.png",
    )

    return {
        "name": name,
        "params": count_parameters(model),
        "epochs": epochs,
        "elapsed_seconds": history.elapsed_seconds,
        "final_train_acc": history.train_acc[-1],
        "best_val_acc": history.best_val_acc,
        "best_epoch": history.best_epoch,
        "val_metrics": {
            "accuracy": val_m["accuracy"],
            "precision_macro": val_m["precision_macro"],
            "recall_macro": val_m["recall_macro"],
            "f1_macro": val_m["f1_macro"],
        },
        "faces_test_metrics": {
            "accuracy": faces_test_m["accuracy"],
            "precision_macro": faces_test_m["precision_macro"],
            "recall_macro": faces_test_m["recall_macro"],
            "f1_macro": faces_test_m["f1_macro"],
            "per_class": faces_test_m["per_class"],
            "confusion_matrix": faces_test_m["confusion_matrix"],
        },
        "utk_test_metrics": {
            "accuracy": utk_test_m["accuracy"],
            "precision_macro": utk_test_m["precision_macro"],
            "recall_macro": utk_test_m["recall_macro"],
            "f1_macro": utk_test_m["f1_macro"],
        },
    }


def plot_summary(results: list[dict], save_path: Path) -> None:
    names = [r["name"] for r in results]
    train_accs = [r["final_train_acc"] * 100 for r in results]
    val_accs = [r["best_val_acc"] * 100 for r in results]
    faces_accs = [r["faces_test_metrics"]["accuracy"] * 100 for r in results]
    utk_accs = [r["utk_test_metrics"]["accuracy"] * 100 for r in results]

    x = range(len(names))
    w = 0.2
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([i - 1.5 * w for i in x], train_accs, w, label="Final Train Acc")
    ax.bar([i - 0.5 * w for i in x], val_accs, w, label="Best Val Acc (Faces)")
    ax.bar([i + 0.5 * w for i in x], faces_accs, w, label="Disjoint Test Acc (Faces)")
    ax.bar([i + 1.5 * w for i in x], utk_accs, w, label="Disjoint Test Acc (UTKFace)")
    ax.axhline(91.0, color="red", linestyle="--", linewidth=1.2, label="91% Target")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(40, 105)
    ax.set_title("Preselected Faces (441 train / 148 val / 148 test): Architecture Comparison")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    set_seed(42)
    torch.set_num_threads(4)
    root = Path(__file__).resolve().parent
    out_dir = root / "outputs" / "preselected"
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = build_benchmark_splits(
        root / "files" / "Lab03-(Faces)" / "Faces",
        root / "files" / "Lab03-(UTKFace)" / "UTKFace",
        seed=42,
    )
    print(
        f"Splits -> faces_train={len(splits['faces_train'])}, "
        f"faces_val={len(splits['faces_val'])}, "
        f"faces_test={len(splits['faces_test'])}, "
        f"utk_test={len(splits['utk_test'])}"
    )

    eval_tf = make_face_transforms(200, augment=False)
    aug_tf = make_face_transforms(200, augment=True)

    train_plain = DataLoader(
        FaceImageDataset(splits["faces_train"], eval_tf), batch_size=32, shuffle=True, num_workers=2
    )
    train_aug = DataLoader(
        FaceImageDataset(splits["faces_train"], aug_tf), batch_size=32, shuffle=True, num_workers=2
    )
    val_loader = DataLoader(
        FaceImageDataset(splits["faces_val"], eval_tf), batch_size=64, shuffle=False, num_workers=2
    )
    faces_test_loader = DataLoader(
        FaceImageDataset(splits["faces_test"], eval_tf), batch_size=64, shuffle=False, num_workers=2
    )
    utk_test_loader = DataLoader(
        FaceImageDataset(splits["utk_test"], eval_tf), batch_size=64, shuffle=False, num_workers=2
    )

    results: list[dict] = []

    # Exp A: Direct 200x200x3 adaptation of digit template (SGD, no aug)
    set_seed(42)
    m_a = TemplateGenderCNN(num_classes=2)
    opt_a = torch.optim.SGD(m_a.parameters(), lr=0.005, momentum=0.9)
    results.append(
        run_experiment(
            "02a_template_sgd",
            m_a,
            train_plain,
            val_loader,
            faces_test_loader,
            utk_test_loader,
            epochs=15,
            optimizer=opt_a,
            scheduler=None,
            out_dir=out_dir,
            title="Exp 2A: Direct Template (200x200x3, SGD, 441 train)",
        )
    )

    # Exp B: Bigger kernels (5x5) + bigger decimation (Pool 4x4)
    set_seed(42)
    m_b = BiggerKernelDecimationCNN(num_classes=2, dropout=0.3)
    opt_b = torch.optim.AdamW(m_b.parameters(), lr=1e-3, weight_decay=1e-4)
    results.append(
        run_experiment(
            "02b_bigger_kernel_pool4",
            m_b,
            train_plain,
            val_loader,
            faces_test_loader,
            utk_test_loader,
            epochs=20,
            optimizer=opt_b,
            scheduler=None,
            out_dir=out_dir,
            title="Exp 2B: Bigger Kernels (5x5) & Pool (4x4), 441 train",
        )
    )

    # Exp C: 5-stage CNN, fewer filters at start (8), extra MLP layer (no aug)
    set_seed(42)
    m_c = OptimizedGenderCNN(
        num_classes=2, start_filters=8, first_kernel=5, hidden_dim=128, dropout=0.4
    )
    opt_c = torch.optim.AdamW(m_c.parameters(), lr=1e-3, weight_decay=1e-4)
    sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=25)
    results.append(
        run_experiment(
            "02c_optimized_5stage_noaug",
            m_c,
            train_plain,
            val_loader,
            faces_test_loader,
            utk_test_loader,
            epochs=25,
            optimizer=opt_c,
            scheduler=sched_c,
            out_dir=out_dir,
            title="Exp 2C: 5-Stage CNN (8->128) + MLP, No Aug, 441 train",
        )
    )

    # Exp D: Same OptimizedGenderCNN + Data Augmentation on preselected 441 train
    set_seed(42)
    m_d = OptimizedGenderCNN(
        num_classes=2, start_filters=8, first_kernel=5, hidden_dim=128, dropout=0.4
    )
    opt_d = torch.optim.AdamW(m_d.parameters(), lr=1e-3, weight_decay=1e-4)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=30)
    results.append(
        run_experiment(
            "02d_optimized_5stage_aug",
            m_d,
            train_aug,
            val_loader,
            faces_test_loader,
            utk_test_loader,
            epochs=30,
            optimizer=opt_d,
            scheduler=sched_d,
            out_dir=out_dir,
            title="Exp 2D: 5-Stage CNN (8->128) + MLP + Augmentation, 441 train",
        )
    )

    plot_summary(results, out_dir / "02_preselected_comparison.png")
    (out_dir / "02_preselected_results.json").write_text(json.dumps(results, indent=2))
    print("\nSaved all preselected experiment results to", out_dir)


if __name__ == "__main__":
    main()
