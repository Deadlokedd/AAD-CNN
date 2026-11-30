"""CLI inference app for human face gender classification (200x200x3 RGB)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from PIL import Image, UnidentifiedImageError
import torch

from src.datasets import GENDER_LABELS, make_face_transforms
from src.models import FastDeepGenderCNN

DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parent
    / "outputs"
    / "utkface"
    / "checkpoints"
    / "03c_fastdeep_full_19k.pt"
)


def load_model(checkpoint_path: Path) -> FastDeepGenderCNN:
    """Load trained FastDeepGenderCNN weights for inference."""
    model = FastDeepGenderCNN(
        num_classes=2, start_filters=16, hidden_dim=128, dropout=0.25
    )
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def predict_image(
    model: FastDeepGenderCNN,
    image_path: Path,
    transform: object,
) -> tuple[str, float, dict[str, float]]:
    """Predict gender label and probabilities for a single image file."""
    with Image.open(image_path) as img:
        tensor = transform(img.convert("RGB")).unsqueeze(0)
    logits = model(tensor)
    probs = torch.softmax(logits, dim=1).squeeze(0)
    pred_id = int(probs.argmax().item())
    return (
        GENDER_LABELS[pred_id],
        float(probs[pred_id].item()),
        {GENDER_LABELS[0]: float(probs[0].item()), GENDER_LABELS[1]: float(probs[1].item())},
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classify human face gender (Men / Women) from 200x200x3 images."
    )
    parser.add_argument(
        "target",
        type=Path,
        help="Path to an image file or directory of images.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to trained model weights (.pt).",
    )
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    model = load_model(args.checkpoint)
    transform = make_face_transforms(200, augment=False)

    if args.target.is_dir():
        paths = sorted(
            p
            for p in args.target.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
    elif args.target.is_file():
        paths = [args.target]
    else:
        raise FileNotFoundError(f"Target not found: {args.target}")

    failures = 0
    for path in paths:
        try:
            label, conf, probs = predict_image(model, path, transform)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            failures += 1
            print(f"[WARN] Skipping {path}: {exc}", file=sys.stderr)
            continue
        print(
            f"{path.name}: {label} ({conf*100:.2f}%) "
            f"[Men={probs['Men']*100:.1f}%, Women={probs['Women']*100:.1f}%]"
        )

    if failures and failures == len(paths):
        sys.exit(1)


if __name__ == "__main__":
    main()
