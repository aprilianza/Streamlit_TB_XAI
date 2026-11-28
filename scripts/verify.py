"""Check that the app's pipeline reproduces the thesis numbers on the 71 test images.

Expected (from models/*_revisi_cv_summary.csv and results/weighting_game_scores_all.csv):
  ResNet-50 fold 5 accuracy 0.7465 ; ViT-B/16 fold 1 accuracy 0.8169
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tbxai  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ex = json.loads((ROOT / "examples" / "examples.json").read_text())

for arch in ["ResNet-50", "ViT-B/16"]:
    model, meta = tbxai.load_model(arch)
    correct, wgs, rolls = 0, [], []
    for e in ex:
        img = tbxai.preprocess(Image.open(ROOT / "examples" / "images" / e["file"]), use_clahe=False)
        mask = tbxai.load_mask(Image.open(ROOT / "examples" / "masks" / e["file"]))
        probs = tbxai.predict(model, img)
        pred = int(probs.argmax())
        correct += tbxai.CLASS_NAMES[pred] == e["label"]
        wgs.append(tbxai.weighting_game(tbxai.gradcam(model, arch, img, pred), mask))
        if arch == "ViT-B/16":
            rolls.append(tbxai.weighting_game(tbxai.attention_rollout(model, img), mask))
    print(f"{arch} fold {meta['fold']}: accuracy {correct / len(ex):.4f} | Grad-CAM WG mean {np.mean(wgs):.2f}%"
          + (f" | Rollout WG mean {np.mean(rolls):.2f}%" if rolls else ""))
