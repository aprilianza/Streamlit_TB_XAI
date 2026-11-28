"""Inference + explainability core, mirroring the thesis notebooks exactly.

- Preprocessing : CLAHE (clip 2.0, tile 8x8, on the LAB L-channel) at the original
                  resolution, then LANCZOS resize to 224x224, then ImageNet normalisation.
- Models        : torchvision ResNet-50 / ViT-B/16 with a Dropout + Linear 2-class head.
- Grad-CAM      : target = predicted class; ResNet-50 at layer4[-1] (7x7),
                  ViT-B/16 at encoder.layers[-1].ln_1 (14x14, CLS token dropped).
- Rollout       : ViT-B/16 Attention Rollout (0.5*A + 0.5*I, row-normalised, all 12 layers).
- Weighting Game: % of heatmap mass that falls inside the lung mask.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import models, transforms

IMAGE_SIZE = 224
CLASS_NAMES = ["normal", "tuberculosis"]
WEIGHTS_DIR = Path(__file__).parent / "weights"
HF_WEIGHTS_REPO = "aprilianza/tb-xai-cnn-vit-weights"
WEIGHT_FILES = {
    "ResNet-50": "resnet50_fold5_fp16.pth",
    "ViT-B/16": "vit_b_16_fold1_fp16.pth",
}

_to_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ----------------------------------------------------------------------------- preprocessing
def apply_clahe(rgb: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """Same as preprocessing_segmentasi/apply_clahe.py (cv2 reads PNGs as 3-channel BGR -> LAB path)."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile)).apply(l)
    out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def preprocess(image: Image.Image, use_clahe: bool = True) -> Image.Image:
    """Return the 224x224 RGB image exactly as the models saw it during training."""
    rgb = np.array(image.convert("RGB"))
    if use_clahe:
        rgb = apply_clahe(rgb)
    return Image.fromarray(rgb).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)


def load_mask(mask: Image.Image) -> np.ndarray:
    m = mask.convert("L")
    if m.size != (IMAGE_SIZE, IMAGE_SIZE):
        m = m.resize((IMAGE_SIZE, IMAGE_SIZE), Image.NEAREST)
    return (np.array(m, dtype=np.float32) > 127).astype(np.float32)


# ----------------------------------------------------------------------------- models
def _build(arch: str) -> nn.Module:
    if arch == "ResNet-50":
        m = models.resnet50(weights=None)
        m.fc = nn.Sequential(nn.Dropout(p=0.5), nn.Linear(m.fc.in_features, 2))
    else:
        m = models.vit_b_16(weights=None)
        m.heads = nn.Sequential(nn.Dropout(p=0.5), nn.Linear(m.heads.head.in_features, 2))
    return m


def _weight_path(arch: str) -> Path:
    """Use weights/ if present (local dev), otherwise download from the Hugging Face model repo."""
    local = WEIGHTS_DIR / WEIGHT_FILES[arch]
    if local.exists():
        return local
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=HF_WEIGHTS_REPO, filename=WEIGHT_FILES[arch]))


def load_model(arch: str) -> tuple[nn.Module, dict]:
    ckpt = torch.load(_weight_path(arch), map_location="cpu", weights_only=False)
    model = _build(arch)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt["state_dict"].items()})
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return model, meta


# ----------------------------------------------------------------------------- inference + XAI
def _vit_reshape(tensor, height=14, width=14):
    if tensor.shape[1] == height * width + 1:
        tensor = tensor[:, 1:, :]
    result = tensor.reshape(tensor.size(0), height, width, tensor.size(2))
    return result.transpose(2, 3).transpose(1, 2)


def predict(model: nn.Module, image_224: Image.Image) -> np.ndarray:
    with torch.no_grad():
        logits = model(_to_tensor(image_224).unsqueeze(0))
    return torch.softmax(logits, dim=1)[0].numpy()


def gradcam(model: nn.Module, arch: str, image_224: Image.Image, target_class: int) -> np.ndarray:
    if arch == "ResNet-50":
        layers, reshape = [model.layer4[-1]], None
    else:
        layers, reshape = [model.encoder.layers[-1].ln_1], _vit_reshape
    with GradCAM(model=model, target_layers=layers, reshape_transform=reshape) as cam:
        heat = cam(input_tensor=_to_tensor(image_224).unsqueeze(0),
                   targets=[ClassifierOutputTarget(int(target_class))])
    return heat[0].astype(np.float32)


def attention_rollout(model: nn.Module, image_224: Image.Image) -> np.ndarray:
    attentions = []
    originals = [(blk.self_attention, blk.self_attention.forward) for blk in model.encoder.layers]

    def patch(orig):
        def fwd(query, key, value, **kwargs):
            kwargs["need_weights"] = True
            kwargs["average_attn_weights"] = True
            out, w = orig(query, key, value, **kwargs)
            attentions.append(w.detach())
            return out, w
        return fwd

    for module, orig in originals:
        module.forward = patch(orig)
    try:
        with torch.no_grad():
            model(_to_tensor(image_224).unsqueeze(0))
    finally:
        for module, orig in originals:
            module.forward = orig

    seq = attentions[0].size(-1)
    eye = torch.eye(seq).unsqueeze(0)
    result = eye.clone()
    for attn in attentions:
        a_hat = 0.5 * attn + 0.5 * eye
        a_hat = a_hat / a_hat.sum(dim=-1, keepdim=True)
        result = torch.bmm(a_hat, result)
    grid = result[0, 0, 1:].reshape(14, 14).numpy().astype(np.float32)
    heat = cv2.resize(grid, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
    lo, hi = heat.min(), heat.max()
    return np.zeros_like(heat) if hi - lo < 1e-12 else (heat - lo) / (hi - lo)


def weighting_game(heatmap: np.ndarray, mask: np.ndarray) -> float:
    total = heatmap.sum()
    return float("nan") if total <= 0 else float((heatmap * mask).sum() / total * 100.0)


# ----------------------------------------------------------------------------- visualisation
def overlay(image_224: Image.Image, heatmap: np.ndarray, mask: np.ndarray | None = None,
            alpha: float = 0.45) -> np.ndarray:
    base = np.array(image_224.convert("RGB"), dtype=np.float32) / 255.0
    colored = cv2.applyColorMap(np.uint8(255 * np.clip(heatmap, 0, 1)), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    out = np.uint8(255 * np.clip((1 - alpha) * base + alpha * colored, 0, 1))
    if mask is not None:
        contours, _ = cv2.findContours((mask > 0).astype(np.uint8) * 255,
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = np.ascontiguousarray(out)
        cv2.drawContours(out, contours, -1, (255, 255, 0), 2)
    return out
