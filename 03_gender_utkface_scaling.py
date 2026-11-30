"""Step 3: Scale training samples from UTKFace and optimize CNN (>91% target)."""

from __future__ import annotations

import argparse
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
    stratified_split_records,
)
from src.engine import (
    evaluate_model,
    plot_confusion_matrix,
    plot_training_curves,
    set_seed,
    train_and_validate,
)
from src.models import FastDeepGenderCNN, TemplateGenderCNN, count_parameters

CLASS_NAMES = ["Men", "Women"]


def run_utk_experiment(
    name: str,
    model: torch.nn.Module,
    train_loader: DataLoader,
    utk_val_loader: DataLoader,
    faces_test_loader: DataLoader,
    utk_test_loader: DataLoader,
    epochs: int,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    out_dir: Path,
    title: str,
) -> dict:
    print(
        f"\n=== {name} | params={count_parameters(model):,} | "
        f"train={len(train_loader.dataset)} | epochs={epochs} ==="
    )
    model, history = train_and_validate(
        model=model,
        train_loader=train_loader,
        val_loader=utk_val_loader,
        epochs=epochs,
        optimizer=optimizer,
        scheduler=scheduler,
        checkpoint_path=out_dir / "checkpoints" / f"{name}.pt",
        verbose=True,
    )

    utk_val_m = evaluate_model(model, utk_val_loader, CLASS_NAMES)
    faces_test_m = evaluate_model(model, faces_test_loader, CLASS_NAMES)
    utk_test_m = evaluate_model(model, utk_test_loader, CLASS_NAMES)

    print(
        f"[{name}] Elapsed: {history.elapsed_seconds:.1f}s | "
        f"Final Train Acc: {history.train_acc[-1]*100:.2f}% | "
        f"Best UTK Val Acc: {history.best_val_acc*100:.2f}% (ep {history.best_epoch}) | "
        f"Faces Test Acc: {faces_test_m['accuracy']*100:.2f}% (F1={faces_test_m['f1_macro']:.4f}) | "
        f"UTK Test Acc: {utk_test_m['accuracy']*100:.2f}% (F1={utk_test_m['f1_macro']:.4f})"
    )

    plot_training_curves(history, title, out_dir / f"{name}_curves.png")
    plot_confusion_matrix(
        faces_test_m["confusion_matrix"],
        CLASS_NAMES,
        f"{name} - Faces Test (Acc={faces_test_m['accuracy']*100:.2f}%)",
        out_dir / f"{name}_cm_faces_test.png",
    )
    plot_confusion_matrix(
        utk_test_m["confusion_matrix"],
        CLASS_NAMES,
        f"{name} - UTKFace Test (Acc={utk_test_m['accuracy']*100:.2f}%)",
        out_dir / f"{name}_cm_utk_test.png",
    )

    return {
        "name": name,
        "params": count_parameters(model),
        "train_samples": len(train_loader.dataset),
        "epochs": epochs,
        "elapsed_seconds": history.elapsed_seconds,
        "final_train_acc": history.train_acc[-1],
        "best_val_acc": history.best_val_acc,
        "best_epoch": history.best_epoch,
        "utk_val_metrics": {
            "accuracy": utk_val_m["accuracy"],
            "precision_macro": utk_val_m["precision_macro"],
            "recall_macro": utk_val_m["recall_macro"],
            "f1_macro": utk_val_m["f1_macro"],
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
            "per_class": utk_test_m["per_class"],
            "confusion_matrix": utk_test_m["confusion_matrix"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["4k", "full", "all"],
        default="all",
        help="Which UTKFace scaling stage to run.",
    )
    args = parser.parse_args()

    set_seed(42)
    torch.set_num_threads(4)
    root = Path(__file__).resolve().parent
    out_dir = root / "outputs" / "utkface"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "03_utkface_results.json"

    existing: dict[str, dict] = {}
    if results_path.exists():
        for item in json.loads(results_path.read_text()):
            existing[item["name"]] = item

    splits = build_benchmark_splits(
        root / "files" / "Lab03-(Faces)" / "Faces",
        root / "files" / "Lab03-(UTKFace)" / "UTKFace",
        seed=42,
    )
    faces_train_names = {r.filename for r in splits["faces_train"]}
    utk_only_pool = [r for r in splits["utk_pool"] if r.filename not in faces_train_names]

    # Hold out 2,000 stratified images from utk_only_pool as UTK validation set
    utk_train_extra, utk_val = stratified_split_records(utk_only_pool, test_size=2000, seed=42)
    utk_train_all = splits["faces_train"] + utk_train_extra

    # 4,000-sample subset (includes faces_train + 3,559 stratified UTK samples)
    _, extra_4k = stratified_split_records(
        utk_train_extra, test_size=4000 - len(splits["faces_train"]), seed=42
    )
    utk_train_4k = splits["faces_train"] + extra_4k

    print(
        f"UTK splits -> train_4k={len(utk_train_4k)}, train_full={len(utk_train_all)}, "
        f"utk_val={len(utk_val)}, faces_test={len(splits['faces_test'])}, utk_test={len(splits['utk_test'])}"
    )

    eval_tf = make_face_transforms(200, augment=False)
    aug_tf = make_face_transforms(200, augment=True)

    utk_val_loader = DataLoader(
        FaceImageDataset(utk_val, eval_tf), batch_size=64, shuffle=False, num_workers=3
    )
    faces_test_loader = DataLoader(
        FaceImageDataset(splits["faces_test"], eval_tf), batch_size=64, shuffle=False, num_workers=2
    )
    utk_test_loader = DataLoader(
        FaceImageDataset(splits["utk_test"], eval_tf), batch_size=64, shuffle=False, num_workers=3
    )

    if args.stage in ("4k", "all"):
        train_4k_plain = DataLoader(
            FaceImageDataset(utk_train_4k, eval_tf), batch_size=64, shuffle=True, num_workers=3
        )
        train_4k_aug = DataLoader(
            FaceImageDataset(utk_train_4k, aug_tf), batch_size=64, shuffle=True, num_workers=3
        )

        # 3A: Direct template on 4,000 samples (for architecture comparison at 4k)
        set_seed(42)
        m_3a = TemplateGenderCNN(num_classes=2)
        opt_3a = torch.optim.AdamW(m_3a.parameters(), lr=5e-4, weight_decay=1e-4)
        res_3a = run_utk_experiment(
            "03a_template_4k",
            m_3a,
            train_4k_plain,
            utk_val_loader,
            faces_test_loader,
            utk_test_loader,
            epochs=10,
            optimizer=opt_3a,
            scheduler=None,
            out_dir=out_dir,
            title="Exp 3A: Template CNN on 4,000 UTKFace samples",
        )
        existing[res_3a["name"]] = res_3a

        # 3B: FastDeepGenderCNN (5 stages, 5x5 stride-2 stem, MLP head + aug) on 4,000 samples
        set_seed(42)
        m_3b = FastDeepGenderCNN(num_classes=2, start_filters=16, hidden_dim=128, dropout=0.35)
        opt_3b = torch.optim.AdamW(m_3b.parameters(), lr=1.2e-3, weight_decay=2e-4)
        sched_3b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_3b, T_max=15)
        res_3b = run_utk_experiment(
            "03b_fastdeep_4k",
            m_3b,
            train_4k_aug,
            utk_val_loader,
            faces_test_loader,
            utk_test_loader,
            epochs=15,
            optimizer=opt_3b,
            scheduler=sched_3b,
            out_dir=out_dir,
            title="Exp 3B: FastDeep 5-Stage CNN + Aug on 4,000 UTKFace samples",
        )
        existing[res_3b["name"]] = res_3b

    if args.stage in ("full", "all"):
        train_full_aug = DataLoader(
            FaceImageDataset(utk_train_all, aug_tf), batch_size=64, shuffle=True, num_workers=3
        )
        set_seed(42)
        m_3c = FastDeepGenderCNN(num_classes=2, start_filters=16, hidden_dim=128, dropout=0.25)
        opt_3c = torch.optim.AdamW(m_3c.parameters(), lr=1.2e-3, weight_decay=1e-4)
        sched_3c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_3c, T_max=14, eta_min=1e-5)
        res_3c = run_utk_experiment(
            "03c_fastdeep_full_19k",
            m_3c,
            train_full_aug,
            utk_val_loader,
            faces_test_loader,
            utk_test_loader,
            epochs=14,
            optimizer=opt_3c,
            scheduler=sched_3c,
            out_dir=out_dir,
            title="Exp 3C: FastDeep 5-Stage CNN + Aug on Full UTKFace (19,409 train)",
        )
        existing[res_3c["name"]] = res_3c

    ordered = [existing[k] for k in sorted(existing.keys())]
    results_path.write_text(json.dumps(ordered, indent=2))
    print("\nSaved UTKFace scaling results to", results_path)


if __name__ == "__main__":
    main()
