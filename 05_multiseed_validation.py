"""Step 5: Repeated multi-seed validation with resampled SHA256-disjoint splits."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.datasets import (
    FaceImageDataset,
    build_benchmark_splits,
    make_face_transforms,
    stratified_split_records,
    verify_disjoint_splits,
)
from src.engine import (
    evaluate_model,
    make_generator,
    seed_worker,
    set_seed,
    train_and_validate,
)
from src.models import (
    BiggerKernelDecimationCNN,
    FastDeepGenderCNN,
    TemplateGenderCNN,
)

CLASS_NAMES = ["Men", "Women"]
SEEDS = [42, 43, 44]


def _make_loader(
    records: list,
    transform: object,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int = 2,
) -> DataLoader:
    return DataLoader(
        FaceImageDataset(records, transform),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        generator=make_generator(seed) if shuffle else None,
    )


def run_single(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    faces_test_loader: DataLoader,
    utk_test_loader: DataLoader,
    epochs: int,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
) -> dict:
    model, history = train_and_validate(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        optimizer=optimizer,
        scheduler=scheduler,
        verbose=False,
    )
    faces_m = evaluate_model(model, faces_test_loader, CLASS_NAMES)
    utk_m = evaluate_model(model, utk_test_loader, CLASS_NAMES)
    return {
        "final_train_acc": history.train_acc[-1],
        "best_val_acc": history.best_val_acc,
        "faces_test_acc": faces_m["accuracy"],
        "faces_test_f1": faces_m["f1_macro"],
        "utk_test_acc": utk_m["accuracy"],
        "utk_test_f1": utk_m["f1_macro"],
        "elapsed_seconds": history.elapsed_seconds,
    }


def summarize_runs(runs: list[dict]) -> dict:
    summary = {}
    for key in [
        "final_train_acc",
        "best_val_acc",
        "faces_test_acc",
        "faces_test_f1",
        "utk_test_acc",
        "utk_test_f1",
    ]:
        vals = np.array([r[key] for r in runs], dtype=float)
        summary[key] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1))}
    return summary


def plot_multiseed_summary(agg: dict[str, dict], save_path: Path) -> None:
    names = list(agg.keys())
    x = np.arange(len(names))
    w = 0.34

    f_means = [agg[n]["summary"]["faces_test_acc"]["mean"] * 100 for n in names]
    f_stds = [agg[n]["summary"]["faces_test_acc"]["std"] * 100 for n in names]
    u_means = [agg[n]["summary"]["utk_test_acc"]["mean"] * 100 for n in names]
    u_stds = [agg[n]["summary"]["utk_test_acc"]["std"] * 100 for n in names]

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    b1 = ax.bar(
        x - w / 2,
        f_means,
        w,
        yerr=f_stds,
        capsize=4,
        label="Disjoint Faces Test (mean ± std)",
        color="#54a24b",
    )
    b2 = ax.bar(
        x + w / 2,
        u_means,
        w,
        yerr=u_stds,
        capsize=4,
        label="Disjoint UTKFace Test (mean ± std)",
        color="#f58518",
    )
    ax.axhline(91.0, color="#d62728", linestyle="--", linewidth=1.3, label="91% Target")

    for bars, stds in ((b1, f_stds), (b2, u_stds)):
        for bar, s in zip(bars, stds):
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}±{s:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h + s),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(55, 105)
    ax.set_title("Multi-Seed Robustness (3 SHA256-Disjoint Splits: Seeds 42, 43, 44)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    torch.set_num_threads(4)
    root = Path(__file__).resolve().parent
    out_dir = root / "outputs" / "multiseed"
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_tf = make_face_transforms(200, augment=False)
    aug_tf = make_face_transforms(200, augment=True)

    buckets: dict[str, list[dict]] = {
        "Template (Faces)": [],
        "BiggerKernelPool4 (Faces)": [],
        "FastDeep (Faces)": [],
        "FastDeep (4k UTKFace)": [],
    }

    for seed in SEEDS:
        print(f"\n--- Running seed={seed} (SHA256-deduplicated splits) ---")
        splits = build_benchmark_splits(
            root / "files" / "Lab03-(Faces)" / "Faces",
            root / "files" / "Lab03-(UTKFace)" / "UTKFace",
            seed=seed,
            dedup_by_hash=True,
        )
        faces_train_names = {r.filename for r in splits["faces_train"]}
        utk_only_pool = [r for r in splits["utk_pool"] if r.filename not in faces_train_names]
        utk_train_extra, utk_val = stratified_split_records(
            utk_only_pool, test_size=2000, seed=seed
        )
        _, extra_4k = stratified_split_records(
            utk_train_extra, test_size=4000 - len(splits["faces_train"]), seed=seed
        )
        utk_train_4k = splits["faces_train"] + extra_4k

        overlaps = verify_disjoint_splits(
            {
                "faces_train": splits["faces_train"],
                "faces_val": splits["faces_val"],
                "faces_test": splits["faces_test"],
                "utk_val": utk_val,
                "utk_test": splits["utk_test"],
                "utk_train_extra": utk_train_extra,
            },
            check_hash=True,
        )
        assert not overlaps, f"Found overlaps for seed={seed}: {overlaps}"
        print(
            f"Verified 0 filename & 0 SHA256 overlaps | "
            f"faces_train={len(splits['faces_train'])}, faces_val={len(splits['faces_val'])}, "
            f"faces_test={len(splits['faces_test'])}, utk_val={len(utk_val)}, utk_test={len(splits['utk_test'])}"
        )

        f_train_plain = _make_loader(splits["faces_train"], eval_tf, 32, True, seed)
        f_train_aug = _make_loader(splits["faces_train"], aug_tf, 32, True, seed)
        f_val = _make_loader(splits["faces_val"], eval_tf, 64, False, seed)
        f_test = _make_loader(splits["faces_test"], eval_tf, 64, False, seed)
        u_val = _make_loader(utk_val, eval_tf, 64, False, seed, num_workers=3)
        u_test = _make_loader(splits["utk_test"], eval_tf, 64, False, seed, num_workers=3)
        u_4k_aug = _make_loader(utk_train_4k, aug_tf, 64, True, seed, num_workers=3)

        # 1. Template on Faces
        set_seed(seed)
        m1 = TemplateGenderCNN(2)
        res1 = run_single(
            m1,
            f_train_plain,
            f_val,
            f_test,
            u_test,
            epochs=15,
            optimizer=torch.optim.SGD(m1.parameters(), lr=0.005, momentum=0.9),
            scheduler=None,
        )
        buckets["Template (Faces)"].append({"seed": seed, **res1})
        print(f"  Template (Faces): Faces={res1['faces_test_acc']*100:.2f}%, UTK={res1['utk_test_acc']*100:.2f}%")

        # 2. BiggerKernelPool4 on Faces
        set_seed(seed)
        m2 = BiggerKernelDecimationCNN(2, dropout=0.3)
        res2 = run_single(
            m2,
            f_train_plain,
            f_val,
            f_test,
            u_test,
            epochs=20,
            optimizer=torch.optim.AdamW(m2.parameters(), lr=1e-3, weight_decay=1e-4),
            scheduler=None,
        )
        buckets["BiggerKernelPool4 (Faces)"].append({"seed": seed, **res2})
        print(f"  BiggerKernelPool4 (Faces): Faces={res2['faces_test_acc']*100:.2f}%, UTK={res2['utk_test_acc']*100:.2f}%")

        # 3. FastDeep on Faces (same architecture as 4k, trained only on Faces)
        set_seed(seed)
        m3 = FastDeepGenderCNN(2, start_filters=16, hidden_dim=128, dropout=0.35)
        opt3 = torch.optim.AdamW(m3.parameters(), lr=1.2e-3, weight_decay=2e-4)
        res3 = run_single(
            m3,
            f_train_aug,
            f_val,
            f_test,
            u_test,
            epochs=25,
            optimizer=opt3,
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt3, T_max=25),
        )
        buckets["FastDeep (Faces)"].append({"seed": seed, **res3})
        print(f"  FastDeep (Faces): Faces={res3['faces_test_acc']*100:.2f}%, UTK={res3['utk_test_acc']*100:.2f}%")

        # 4. FastDeep on 4,000 UTKFace
        set_seed(seed)
        m4 = FastDeepGenderCNN(2, start_filters=16, hidden_dim=128, dropout=0.35)
        opt4 = torch.optim.AdamW(m4.parameters(), lr=1.2e-3, weight_decay=2e-4)
        res4 = run_single(
            m4,
            u_4k_aug,
            u_val,
            f_test,
            u_test,
            epochs=15,
            optimizer=opt4,
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt4, T_max=15),
        )
        buckets["FastDeep (4k UTKFace)"].append({"seed": seed, **res4})
        print(f"  FastDeep (4k UTKFace): Faces={res4['faces_test_acc']*100:.2f}%, UTK={res4['utk_test_acc']*100:.2f}%")

    aggregated = {
        name: {"runs": runs, "summary": summarize_runs(runs)}
        for name, runs in buckets.items()
    }
    (out_dir / "05_multiseed_results.json").write_text(json.dumps(aggregated, indent=2))
    plot_multiseed_summary(aggregated, out_dir / "05_multiseed_summary.png")
    print("\nSaved multi-seed validation results to", out_dir)


if __name__ == "__main__":
    main()
