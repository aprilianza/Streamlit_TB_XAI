"""Shrink the training checkpoints into small inference-only weights for the app.

The training checkpoints also store the optimizer state, so only `model_state_dict`
is kept here, stored in float16 (it is converted back to float32 when loaded).

The fold chosen per model is the one whose test accuracy is closest to the
5-fold mean, so the demo shows a representative model rather than the best one:
  - ResNet-50 fold 5 : 74.65% (5-fold mean 75.21%)
  - ViT-B/16  fold 1 : 81.69% (5-fold mean 81.69%)

Usage (from the tb-xai-streamlit folder):
    python scripts/slim_checkpoints.py --models-dir "../models"
"""
import argparse
from pathlib import Path

import torch

SELECTION = {
    "resnet50": ("best_resnet50_revisi_fold5.pth", 5),
    "vit_b_16": ("best_vit_b_16_revisi_fold1.pth", 1),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=Path, default=Path("../models"))
    parser.add_argument("--out-dir", type=Path, default=Path("weights"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for arch, (filename, fold) in SELECTION.items():
        ckpt = torch.load(args.models_dir / filename, map_location="cpu", weights_only=False)
        state = {k: v.half() if v.is_floating_point() else v for k, v in ckpt["model_state_dict"].items()}
        out = {
            "arch": arch,
            "fold": fold,
            "epoch": ckpt.get("epoch"),
            "class_names": ckpt.get("class_names"),
            "trainable_ratio": ckpt.get("trainable_ratio"),
            "state_dict": state,
        }
        out_path = args.out_dir / f"{arch}_fold{fold}_fp16.pth"
        torch.save(out, out_path)
        print(f"{filename} -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB), classes={out['class_names']}")


if __name__ == "__main__":
    main()
