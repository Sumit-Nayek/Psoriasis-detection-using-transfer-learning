# Psoriasis Detection using Transfer Learning

Binary image classifier (psoriasis-affected vs. normal skin patches) using
MobileNetV2 transfer learning. Companion codebase to the published
CAD-PsorNet paper (Chakraborty et al., Scientific Reports 14(1):26557, 2024).

## Layout

- `src/config.py` — image size, data paths, hyperparameters, CV folds
- `src/data.py` — loads and preprocesses disease/normal image patches
- `src/model.py` — MobileNetV2 + Dense head, two-phase (frozen -> fine-tune) build
- `src/metrics.py` — confusion-matrix-derived accuracy/sensitivity/specificity/F1, ROC-AUC
- `src/train.py` — stratified 5-fold CV training entrypoint
- `src/evaluate.py` — evaluates a saved model checkpoint on a held-out set
- `src/serve.py` — FastAPI inference service (`/predict`, `/health`)
- `tests/test_metrics.py` — unit tests for the metrics module
- `Dockerfile` / `.dockerignore` — container build for `src/serve.py`
- `.claude/skills/` — train-model, evaluate-model, deploy-model
- `Mobile_Net_parameter_tuweking.ipynb` — original Colab exploration notebook, kept for history; superseded by `src/`

## Data

Expects two directories of images:

```
data/disease_with_online_data/*.jpg
data/normal/*.jpg
```

The original notebook read these from Google Drive; paths are now
configurable via `src/config.py` or the `--disease-dir`/`--normal-dir` CLI
flags on `train.py`/`evaluate.py`.

## Running

```bash
pip install -r requirements.txt
python -m src.train --disease-dir data/disease_with_online_data --normal-dir data/normal
python -m src.evaluate model.keras --disease-dir data/disease_with_online_data --normal-dir data/normal
pytest tests/
```

## Deployment

Serve a trained model as a REST API with `src/serve.py`:

```bash
MODEL_PATH=model.keras uvicorn src.serve:app --host 0.0.0.0 --port 8000
# or, containerized:
docker build -t psoriasis-api .
docker run -p 8000:8000 -v $(pwd)/model.keras:/app/model.keras -e MODEL_PATH=/app/model.keras psoriasis-api
```

The model weights are intentionally not baked into the Docker image — mount
`model.keras` at runtime so a retrained model can be swapped without a rebuild.

## Notes for future edits

- Base model is MobileNetV2 (not v1) with AdamW, matching the published CAD-PsorNet result. The original notebook used MobileNetV1 + SGD as an earlier tuning experiment — don't regress to that combination.
- `base_model.trainable` must be a real boolean assignment. The original notebook had a typo (`tranable`) that silently no-opped and left the base unfrozen; keep this correct in `src/model.py`.
- Fine-tuning is two-phase: train with `build_model()` (base frozen) first, then `build_model(fine_tune_at=N)` to unfreeze the top N base layers at a lower learning rate.
- This is a medical diagnosis task — prefer catching false negatives (missed disease) over false positives when tuning the decision threshold or class weights.
