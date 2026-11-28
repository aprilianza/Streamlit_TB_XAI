import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import tbxai

ROOT = Path(__file__).parent
EXAMPLES_DIR = ROOT / "examples"
ARCHS = ["ResNet-50", "ViT-B/16"]

st.set_page_config(page_title="TB X-Ray XAI: CNN vs ViT", page_icon="🫁", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def get_model(arch: str):
    return tbxai.load_model(arch)


@st.cache_data
def load_examples() -> list[dict]:
    meta_path = EXAMPLES_DIR / "examples.json"
    return json.loads(meta_path.read_text()) if meta_path.exists() else []


# ============================================================================ sidebar
st.sidebar.title("🫁 TB X-Ray XAI")
st.sidebar.caption("Explainability comparison of ResNet-50 (CNN) and ViT-B/16 (Vision Transformer) "
                   "for tuberculosis detection on chest X-rays.")

source = st.sidebar.radio("Image source", ["Test set example", "Upload your own"])

image, mask, true_label, already_preprocessed = None, None, None, False

if source == "Test set example":
    examples = load_examples()
    labels = [f"{e['file']} — {e['label']} ({e['county']})" for e in examples]
    idx = st.sidebar.selectbox("Select image", range(len(examples)), format_func=lambda i: labels[i])
    ex = examples[idx]
    image = Image.open(EXAMPLES_DIR / "images" / ex["file"])
    mask = tbxai.load_mask(Image.open(EXAMPLES_DIR / "masks" / ex["file"]))
    true_label = ex["label"]
    already_preprocessed = True
else:
    up = st.sidebar.file_uploader("Chest X-ray image (PNG/JPG)", type=["png", "jpg", "jpeg", "bmp"])
    up_mask = st.sidebar.file_uploader("Lung mask (optional, for the Weighting Game score)",
                                       type=["png", "jpg", "jpeg", "bmp"])
    already_preprocessed = st.sidebar.checkbox("Image is already CLAHE-enhanced", value=False,
                                               help="Tick this if CLAHE has already been applied, "
                                                    "so it is not applied twice.")
    if up is not None:
        image = Image.open(up)
    if up_mask is not None:
        mask = tbxai.load_mask(Image.open(up_mask))

st.sidebar.divider()
selected = st.sidebar.multiselect("Models", ARCHS, default=ARCHS)
alpha = st.sidebar.slider("Heatmap opacity", 0.1, 0.9, 0.45, 0.05)

# ============================================================================ main
st.title("Tuberculosis Detection with Explainable AI")

if image is None:
    st.info("Upload a chest X-ray image in the sidebar, or select an example from the test set.")
elif not selected:
    st.info("Select at least one model in the sidebar.")
else:
    img224 = tbxai.preprocess(image, use_clahe=not already_preprocessed)

    cols = st.columns(len(selected) + 1)
    with cols[0]:
        st.markdown("**Input (after preprocessing)**")
        st.image(tbxai.overlay(img224, np.zeros((224, 224), np.float32), mask, alpha=0.0)
                 if mask is not None else img224, width="stretch")
        if true_label:
            st.caption(f"Ground truth: **{true_label}**")
        if mask is not None:
            st.caption(f"Yellow outline = lung mask · lungs cover {mask.mean() * 100:.1f}% of the image "
                       f"(= score of a uniform heatmap / *chance level*)")

    rows = []
    for col, arch in zip(cols[1:], selected):
        model, _ = get_model(arch)
        with st.spinner(f"Running {arch}..."):
            probs = tbxai.predict(model, img224)
            pred = int(probs.argmax())
            heat = tbxai.gradcam(model, arch, img224, pred)
        wg = tbxai.weighting_game(heat, mask) if mask is not None else None
        label = tbxai.CLASS_NAMES[pred]
        with col:
            st.markdown(f"**{arch} — Grad-CAM**")
            st.image(tbxai.overlay(img224, heat, mask, alpha), width="stretch")
            st.metric("Prediction", label.capitalize(), f"{probs[pred] * 100:.1f}% confidence",
                      delta_color="off")
            st.progress(float(probs[1]), text=f"P(tuberculosis) = {probs[1] * 100:.1f}%")
            if wg is not None:
                st.metric("Weighting Game", f"{wg:.2f}%",
                          f"{wg - mask.mean() * 100:+.2f} pp vs chance", delta_color="normal")
        rows.append({"Model": arch, "Prediction": label, "P(TB)": probs[1], "Weighting Game (%)": wg})

    st.divider()
    st.markdown("**Summary**")
    st.dataframe(pd.DataFrame(rows).style.format({"P(TB)": "{:.1%}", "Weighting Game (%)": "{:.2f}"},
                                                 na_rep="—"),
                 hide_index=True, width="stretch")

    with st.expander("How to read the results"):
        st.markdown(
            "- **Grad-CAM** is computed for the model's **predicted class** (not the ground-truth label), "
            "at each model's native resolution: 7×7 (ResNet-50 `layer4`) and 14×14 (ViT-B/16, `ln_1` of the last block).\n"
            "- **Weighting Game** = the percentage of total heatmap weight that falls inside the lung mask. "
            "A uniform heatmap scores exactly the lung-area fraction — that is the *chance level*.\n"
            "- A score only slightly above chance level means the heatmap is not truly focused on the lungs."
        )
