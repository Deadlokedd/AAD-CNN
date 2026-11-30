"""Dataset utilities for UTKFace and preselected Lab03-(Faces) gender classification."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset
from torchvision import transforms

GENDER_LABELS = {0: "Men", 1: "Women"}


@dataclass(frozen=True)
class FaceRecord:
    """Metadata for a single face image."""

    path: str
    filename: str
    gender: int  # 0 = Men (male), 1 = Women (female)
    age: int
    race: int


def parse_utk_filename(filename: str) -> tuple[int, int, int] | None:
    """Parse [age]_[gender]_[race]_[date&time].jpg filename.

    Returns (age, gender, race) or None if the filename does not match the spec.
    """
    parts = filename.split("_")
    if len(parts) < 4:
        return None
    if not (parts[0].isdigit() and parts[1] in ("0", "1") and parts[2].isdigit()):
        return None
    return int(parts[0]), int(parts[1]), int(parts[2])


def load_preselected_faces(faces_root: str | Path) -> list[FaceRecord]:
    """Load records from Lab03-(Faces)/Faces/{Men,Women}."""
    root = Path(faces_root)
    records: list[FaceRecord] = []
    for gender_id, folder_name in GENDER_LABELS.items():
        folder = root / folder_name
        if not folder.is_dir():
            raise FileNotFoundError(f"Expected folder not found: {folder}")
        for fname in sorted(os.listdir(folder)):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            parsed = parse_utk_filename(fname)
            if parsed is None:
                continue
            age, parsed_gender, race = parsed
            # Trust directory label while verifying consistency with UTKFace filename
            if parsed_gender != gender_id:
                raise ValueError(
                    f"Gender mismatch for {fname} in {folder_name}: parsed {parsed_gender}"
                )
            records.append(
                FaceRecord(
                    path=str(folder / fname),
                    filename=fname,
                    gender=gender_id,
                    age=age,
                    race=race,
                )
            )
    return records


def load_utkface_records(utk_root: str | Path) -> list[FaceRecord]:
    """Load all validly named face records from Lab03-(UTKFace)/UTKFace."""
    root = Path(utk_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Expected folder not found: {root}")
    records: list[FaceRecord] = []
    for fname in sorted(os.listdir(root)):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        parsed = parse_utk_filename(fname)
        if parsed is None:
            continue
        age, gender, race = parsed
        records.append(
            FaceRecord(
                path=str(root / fname),
                filename=fname,
                gender=gender,
                age=age,
                race=race,
            )
        )
    return records


def stratified_split_records(
    records: Sequence[FaceRecord],
    test_size: float | int,
    seed: int = 42,
) -> tuple[list[FaceRecord], list[FaceRecord]]:
    """Split FaceRecord sequence stratified by gender."""
    labels = [r.gender for r in records]
    idx = np.arange(len(records))
    idx_a, idx_b = train_test_split(
        idx, test_size=test_size, stratify=labels, random_state=seed
    )
    return [records[i] for i in idx_a], [records[i] for i in idx_b]


def compute_sha256(path: str | Path) -> str:
    """Compute SHA256 digest of an image file for exact content deduplication."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def deduplicate_by_hash(records: Sequence[FaceRecord]) -> list[FaceRecord]:
    """Keep the first FaceRecord per unique file SHA256 digest."""
    seen_hashes: set[str] = set()
    unique: list[FaceRecord] = []
    for r in records:
        digest = compute_sha256(r.path)
        if digest not in seen_hashes:
            seen_hashes.add(digest)
            unique.append(r)
    return unique


def verify_disjoint_splits(
    groups: dict[str, Sequence[FaceRecord]], check_hash: bool = True
) -> dict[str, dict[str, int]]:
    """Verify pairwise disjointness by filename and optionally SHA256 content hash."""
    names = {k: {r.filename for r in v} for k, v in groups.items()}
    hashes = (
        {k: {compute_sha256(r.path) for r in v} for k, v in groups.items()}
        if check_hash
        else {}
    )
    overlaps: dict[str, dict[str, int]] = {}
    keys = list(groups.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            n_ov = len(names[a] & names[b])
            h_ov = len(hashes[a] & hashes[b]) if check_hash else 0
            if n_ov or h_ov:
                overlaps[f"{a}<->{b}"] = {"filename": n_ov, "sha256": h_ov}
    return overlaps


def build_benchmark_splits(
    faces_root: str | Path,
    utk_root: str | Path,
    seed: int = 42,
    dedup_by_hash: bool = False,
) -> dict[str, list[FaceRecord]]:
    """Build disjoint splits across Lab03-(Faces) and UTKFace.

    When dedup_by_hash=True, exact byte-identical images (even under different
    filenames) are deduplicated prior to splitting so all splits are disjoint by
    both filename and SHA256 content hash.
    """
    faces_all = load_preselected_faces(faces_root)
    if dedup_by_hash:
        faces_all = deduplicate_by_hash(faces_all)

    faces_trainval, faces_test = stratified_split_records(
        faces_all, test_size=0.20, seed=seed
    )
    faces_train, faces_val = stratified_split_records(
        faces_trainval, test_size=0.25, seed=seed
    )

    faces_filenames = {r.filename for r in faces_all}
    faces_hashes = (
        {compute_sha256(r.path) for r in faces_all} if dedup_by_hash else set()
    )
    utk_all = load_utkface_records(utk_root)
    utk_non_faces = [
        r
        for r in utk_all
        if r.filename not in faces_filenames
        and (not dedup_by_hash or compute_sha256(r.path) not in faces_hashes)
    ]
    if dedup_by_hash:
        utk_non_faces = deduplicate_by_hash(utk_non_faces)

    utk_remaining, utk_test = stratified_split_records(
        utk_non_faces, test_size=2000, seed=seed
    )

    # Combine remaining UTKFace with faces_train (excluding faces_val and faces_test!)
    # so expanded training sets never include faces_val, faces_test, or utk_test.
    forbidden = {r.filename for r in (faces_val + faces_test + utk_test)}
    utk_pool = [r for r in (faces_train + utk_remaining) if r.filename not in forbidden]
    seen: set[str] = set()
    dedup_pool: list[FaceRecord] = []
    for r in utk_pool:
        if r.filename not in seen:
            seen.add(r.filename)
            dedup_pool.append(r)

    return {
        "faces_train": faces_train,
        "faces_val": faces_val,
        "faces_test": faces_test,
        "utk_test": utk_test,
        "utk_pool": dedup_pool,
    }


def verify_image_integrity(records: Sequence[FaceRecord]) -> dict[str, object]:
    """Open and decode every image to verify size, RGB mode, and absence of corruption."""
    from collections import Counter

    sizes: Counter[tuple[int, int]] = Counter()
    modes: Counter[str] = Counter()
    corrupt: list[tuple[str, str]] = []
    for r in records:
        try:
            with Image.open(r.path) as img:
                img.load()
                sizes[img.size] += 1
                modes[img.mode] += 1
        except Exception as exc:
            corrupt.append((r.filename, str(exc)))
    return {
        "total_checked": len(records),
        "valid_count": len(records) - len(corrupt),
        "corrupt_count": len(corrupt),
        "corrupt_files": corrupt,
        "sizes": dict(sizes),
        "modes": dict(modes),
    }


def make_face_transforms(
    image_size: int = 200,
    augment: bool = False,
) -> transforms.Compose:
    """Create standard preprocessing / augmentation transforms for 200x200x3 faces."""
    ops: list[Callable] = [transforms.Resize((image_size, image_size))]
    if augment:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(
                    degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)
                ),
                transforms.ColorJitter(
                    brightness=0.15, contrast=0.15, saturation=0.10
                ),
            ]
        )
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )
    return transforms.Compose(ops)


class FaceImageDataset(Dataset):
    """PyTorch Dataset wrapping a list of FaceRecord items."""

    def __init__(
        self,
        records: Iterable[FaceRecord],
        transform: Callable | None = None,
    ) -> None:
        self.records = list(records)
        self.transform = transform or make_face_transforms(200, augment=False)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        with Image.open(rec.path) as img:
            rgb = img.convert("RGB")
            tensor = self.transform(rgb)
        return tensor, rec.gender
