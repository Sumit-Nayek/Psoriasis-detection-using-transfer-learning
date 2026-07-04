---
name: train-model
description: Run stratified 5-fold cross-validated training for the psoriasis MobileNetV2 classifier. Use when the user asks to train, retrain, or run cross-validation on the psoriasis detection model.
---

Run training for the psoriasis vs. normal patch classifier in this repo.

## Steps

1. Confirm `data/disease_with_online_data/` and `data/normal/` exist and contain images (or ask the user for the correct `--disease-dir`/`--normal-dir` paths).
2. Ensure dependencies are installed: `pip install -r requirements.txt`.
3. Run: `python -m src.train --disease-dir <disease_dir> --normal-dir <normal_dir>`
4. Report the printed accuracy, ROC-AUC, and confusion-matrix metrics back to the user.
5. If GPU/OOM issues occur, suggest lowering `BATCH_SIZE` in `src/config.py` rather than changing the model architecture.

Do not modify `src/model.py`'s architecture unless the user explicitly asks for an architecture change — this pipeline is meant to reproduce the CAD-PsorNet result (MobileNetV2 + AdamW, two-phase fine-tuning).
