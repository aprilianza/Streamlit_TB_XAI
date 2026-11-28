# TB X-Ray XAI — CNN vs Vision Transformer

Prototype for the undergraduate thesis *"Comparative Explainability of CNN and Vision Transformer for
Tuberculosis Detection using Chest X-Ray"* (Aprilianza Muhammad Yusup, Putu Harry Gunawan — Telkom University).

Features:
- Normal / tuberculosis classification with ResNet-50 and ViT-B/16, side by side
- Grad-CAM heatmaps for the predicted class
- **Weighting Game** score against the lung mask, compared with the chance level
- The 71 held-out test images (never used in training) as ready-to-use examples

## Structure

```
app.py                        Streamlit UI
tbxai.py                      preprocessing, models, Grad-CAM, Weighting Game
examples/                     71 test-set images + lung masks
scripts/slim_checkpoints.py   builds weights/ (1 fold per model, float16) from the training checkpoints
scripts/prepare_examples.py   builds examples/ from the dataset
scripts/verify.py             checks the app's accuracy & Weighting Game against the thesis results
```

Model weights are hosted on Hugging Face: [aprilianza/tb-xai-cnn-vit-weights](https://huggingface.co/aprilianza/tb-xai-cnn-vit-weights)
and downloaded automatically on first run (or read from `weights/` if that folder exists).

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy

Streamlit Community Cloud → Create app → this repo, branch `main`, file `app.py`.
