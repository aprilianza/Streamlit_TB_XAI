# TB X-Ray XAI — CNN vs Vision Transformer

Prototype Tugas Akhir *"Comparative Explainability of CNN and Vision Transformer for Tuberculosis
Detection using Chest X-Ray"* (Aprilianza Muhammad Yusup, Putu Harry Gunawan — Telkom University).

Fitur:
- Klasifikasi normal / tuberculosis dengan ResNet-50 dan ViT-B/16, berdampingan
- Heatmap Grad-CAM (kelas prediksi) dan Attention Rollout (ViT-B/16)
- Skor **Weighting Game** terhadap mask paru, dibandingkan dengan *chance level*
- 71 citra test set (tidak pernah dipakai saat training) sebagai contoh siap pakai

> Hanya untuk demonstrasi penelitian, **bukan alat diagnosis medis**.

## Struktur

```
app.py                        UI Streamlit
tbxai.py                      preprocessing, model, Grad-CAM, Attention Rollout, Weighting Game
examples/                     71 citra test set + mask paru
scripts/slim_checkpoints.py   membuat weights/ (1 fold per model, float16) dari checkpoint training
scripts/prepare_examples.py   membuat examples/ dari dataset
scripts/verify.py             cek akurasi & Weighting Game app vs hasil penelitian
```

Bobot model disimpan di Hugging Face: [aprilianza/tb-xai-cnn-vit-weights](https://huggingface.co/aprilianza/tb-xai-cnn-vit-weights)
dan di-download otomatis saat app pertama kali jalan (atau dibaca dari `weights/` jika folder itu ada).

## Menjalankan lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy

Streamlit Community Cloud → New app → pilih repo ini, branch `main`, file `app.py`, Python 3.12.
