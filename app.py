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


@st.cache_resource(show_spinner="Memuat model...")
def get_model(arch: str):
    return tbxai.load_model(arch)


@st.cache_data
def load_examples() -> list[dict]:
    meta_path = EXAMPLES_DIR / "examples.json"
    return json.loads(meta_path.read_text()) if meta_path.exists() else []


# ============================================================================ sidebar
st.sidebar.title("🫁 TB X-Ray XAI")
st.sidebar.caption("Prototype Tugas Akhir — perbandingan explainability ResNet-50 (CNN) dan ViT-B/16 (Transformer).")

source = st.sidebar.radio("Sumber citra", ["Contoh dari test set", "Upload sendiri"])

image, mask, true_label, already_preprocessed = None, None, None, False

if source == "Contoh dari test set":
    examples = load_examples()
    labels = [f"{e['file']} — {e['label']} ({e['county']})" for e in examples]
    idx = st.sidebar.selectbox("Pilih citra", range(len(examples)), format_func=lambda i: labels[i])
    ex = examples[idx]
    image = Image.open(EXAMPLES_DIR / "images" / ex["file"])
    mask = tbxai.load_mask(Image.open(EXAMPLES_DIR / "masks" / ex["file"]))
    true_label = ex["label"]
    already_preprocessed = True
    st.sidebar.caption("Citra contoh sudah melalui CLAHE + resize 224 (sama seperti data penelitian).")
else:
    up = st.sidebar.file_uploader("Citra chest X-ray (PNG/JPG)", type=["png", "jpg", "jpeg", "bmp"])
    up_mask = st.sidebar.file_uploader("Mask paru (opsional, untuk skor Weighting Game)", type=["png", "jpg", "jpeg", "bmp"])
    already_preprocessed = st.sidebar.checkbox("Citra sudah di-CLAHE", value=False,
                                               help="Centang jika citra sudah melalui CLAHE agar tidak diproses dua kali.")
    if up is not None:
        image = Image.open(up)
    if up_mask is not None:
        mask = tbxai.load_mask(Image.open(up_mask))

st.sidebar.divider()
selected = st.sidebar.multiselect("Model", ARCHS, default=ARCHS)
show_rollout = st.sidebar.checkbox("Tampilkan Attention Rollout (ViT-B/16)", value=True)
alpha = st.sidebar.slider("Transparansi heatmap", 0.1, 0.9, 0.45, 0.05)

st.sidebar.divider()
st.sidebar.warning("Hanya untuk demonstrasi penelitian. **Bukan alat diagnosis medis.**")

# ============================================================================ main
tab_demo, tab_results, tab_about = st.tabs(["🔬 Demo", "📊 Hasil Penelitian", "ℹ️ Tentang"])

with tab_demo:
    if image is None:
        st.info("Upload citra chest X-ray di sidebar, atau pilih citra contoh dari test set.")
    elif not selected:
        st.info("Pilih minimal satu model di sidebar.")
    else:
        img224 = tbxai.preprocess(image, use_clahe=not already_preprocessed)

        cols = st.columns(len(selected) + 1)
        with cols[0]:
            st.markdown("**Input (setelah preprocessing)**")
            st.image(tbxai.overlay(img224, np.zeros((224, 224), np.float32), mask, alpha=0.0)
                     if mask is not None else img224, width="stretch")
            if true_label:
                st.caption(f"Label sebenarnya: **{true_label}**")
            if mask is not None:
                st.caption(f"Garis kuning = batas mask paru · luas paru {mask.mean() * 100:.1f}% citra "
                           f"(= skor heatmap seragam / *chance level*)")

        rows = []
        for col, arch in zip(cols[1:], selected):
            model, meta = get_model(arch)
            with st.spinner(f"Menjalankan {arch}..."):
                probs = tbxai.predict(model, img224)
                pred = int(probs.argmax())
                heat = tbxai.gradcam(model, arch, img224, pred)
            wg = tbxai.weighting_game(heat, mask) if mask is not None else None
            with col:
                st.markdown(f"**{arch} — Grad-CAM**")
                st.image(tbxai.overlay(img224, heat, mask, alpha), width="stretch")
                label = tbxai.CLASS_NAMES[pred]
                st.metric("Prediksi", label.capitalize(), f"{probs[pred] * 100:.1f}% confidence",
                          delta_color="off")
                st.progress(float(probs[1]), text=f"P(tuberculosis) = {probs[1] * 100:.1f}%")
                if wg is not None:
                    st.metric("Weighting Game", f"{wg:.2f}%",
                              f"{wg - mask.mean() * 100:+.2f} pp vs chance", delta_color="normal")
            rows.append({"Model": arch, "Metode": "Grad-CAM", "Prediksi": label,
                         "P(TB)": probs[1], "Weighting Game (%)": wg})

            if arch == "ViT-B/16" and show_rollout:
                with st.spinner("Menghitung Attention Rollout..."):
                    roll = tbxai.attention_rollout(model, img224)
                rwg = tbxai.weighting_game(roll, mask) if mask is not None else None
                rows.append({"Model": arch, "Metode": "Attention Rollout", "Prediksi": label,
                             "P(TB)": probs[1], "Weighting Game (%)": rwg})
                rollout_img = (roll, rwg)

        if "ViT-B/16" in selected and show_rollout:
            st.divider()
            c1, c2 = st.columns([1, 2])
            with c1:
                st.markdown("**ViT-B/16 — Attention Rollout**")
                st.image(tbxai.overlay(img224, rollout_img[0], mask, alpha), width="stretch")
                if rollout_img[1] is not None:
                    st.metric("Weighting Game", f"{rollout_img[1]:.2f}%",
                              f"{rollout_img[1] - mask.mean() * 100:+.2f} pp vs chance")
            with c2:
                st.markdown("**Ringkasan**")
                df = pd.DataFrame(rows)
                st.dataframe(df.style.format({"P(TB)": "{:.1%}", "Weighting Game (%)": "{:.2f}"}, na_rep="—"),
                             hide_index=True, width="stretch")
                st.caption("Di penelitian, mengganti Grad-CAM dengan Attention Rollout menurunkan skor ViT-B/16 "
                           "dari 27.32% menjadi 9.00% — metode atribusi lebih berpengaruh daripada arsitektur.")
        elif rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        with st.expander("Cara membaca hasil"):
            st.markdown(
                "- **Grad-CAM** dihitung terhadap **kelas yang diprediksi** model (bukan label sebenarnya), "
                "pada resolusi asli tiap model: 7×7 (ResNet-50 `layer4`) dan 14×14 (ViT-B/16 `ln_1` blok terakhir).\n"
                "- **Weighting Game** = persentase total bobot heatmap yang jatuh di dalam mask paru. "
                "Heatmap seragam akan mendapat skor sama dengan luas paru — itulah *chance level*.\n"
                "- Skor yang hanya sedikit di atas *chance level* berarti heatmap belum benar-benar fokus ke paru."
            )

with tab_results:
    st.subheader("Hasil utama (5-fold CV, test set 71 citra)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Akurasi ResNet-50", "75.21%", "95% CI [72.56, 77.86]", delta_color="off")
    c2.metric("Akurasi ViT-B/16", "81.69%", "95% CI [78.93, 84.46]", delta_color="off")
    c3.metric("Chance-level baseline (WG)", "25.57%", "heatmap seragam", delta_color="off")

    st.markdown("**Weighting Game (Grad-CAM, predicted class)**")
    st.dataframe(pd.DataFrame([
        {"Varian": "V0 — resolusi asli (7×7 vs 14×14)", "ResNet-50": 27.69, "ViT-B/16": 27.32, "p (Wilcoxon)": 0.727, "Effect size r": 0.029},
        {"Varian": "V1 — disamakan 7×7", "ResNet-50": 27.69, "ViT-B/16": 27.19, "p (Wilcoxon)": 0.647, "Effect size r": 0.038},
        {"Varian": "V2 — disamakan 14×14 (ResNet layer3)", "ResNet-50": 24.99, "ViT-B/16": 27.32, "p (Wilcoxon)": 0.130, "Effect size r": 0.127},
    ]), hide_index=True, width="stretch")

    st.markdown("**Metode atribusi pada ViT-B/16**")
    st.dataframe(pd.DataFrame([
        {"Metode": "Grad-CAM", "Weighting Game (%)": 27.32},
        {"Metode": "Attention Rollout", "Weighting Game (%)": 9.00},
    ]), hide_index=True)
    st.caption("p = 2.43 × 10⁻¹³, r = 0.615 (efek besar).")

    st.success(
        "**Kesimpulan:** setelah kapasitas parameter yang dilatih disetarakan (19.00% vs 16.52%) dan lokalisasi "
        "dibandingkan dengan chance level, kesenjangan explainability CNN vs Transformer tidak terbukti. "
        "ViT-B/16 lebih akurat, tetapi kualitas lokalisasi Grad-CAM kedua model setara dan hanya sekitar 2 pp di atas chance."
    )

with tab_about:
    st.markdown(
        """
### Comparative Explainability of CNN and Vision Transformer for Tuberculosis Detection using Chest X-Ray

**Aprilianza Muhammad Yusup** · **Putu Harry Gunawan** — School of Computing, Telkom University

**Data:** Shenzhen + Montgomery chest X-ray dengan mask paru (704 citra: 359 normal, 345 TB).

**Preprocessing:** CLAHE (clip limit 2.0, tile 8×8) → resize 224×224 → normalisasi ImageNet.

**Model:**
- ResNet-50, fine-tune `layer4[-1]` + head → 19.00% parameter dilatih
- ViT-B/16, fine-tune 2 encoder block terakhir + head → 16.52% parameter dilatih

**Model di demo ini** adalah satu fold dari 5-fold cross-validation, yaitu fold yang akurasinya paling dekat
dengan rata-rata (ResNet-50 fold 5: 74.65%, ViT-B/16 fold 1: 81.69%), sehingga mewakili performa rata-rata,
bukan fold terbaik. Bobot disimpan dalam float16 untuk menghemat ukuran.

**Keterbatasan:** dataset kecil dan hanya dari dua rumah sakit; model tidak divalidasi untuk penggunaan klinis.
"""
    )
