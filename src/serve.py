"""FastAPI inference service for the psoriasis classifier.

Usage:
    MODEL_PATH=model.keras uvicorn src.serve:app --host 0.0.0.0 --port 8000
"""

import io
import os
from typing import Optional

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from . import config

MODEL_PATH = os.environ.get("MODEL_PATH", "model.keras")

app = FastAPI(title="Psoriasis Detection API")
_model: Optional[tf.keras.Model] = None


def _get_model() -> tf.keras.Model:
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise HTTPException(status_code=503, detail=f"Model not found at {MODEL_PATH}")
        _model = tf.keras.models.load_model(MODEL_PATH)
    return _model


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image")

    image_bytes = await file.read()
    image = (
        Image.open(io.BytesIO(image_bytes))
        .convert("RGB")
        .resize((config.IMG_SIZE, config.IMG_SIZE))
    )
    array = preprocess_input(np.array(image, dtype=np.float32))[np.newaxis, ...]

    model = _get_model()
    probability_normal = float(model.predict(array, verbose=0)[0][0])
    label = "normal" if probability_normal >= 0.5 else "psoriasis"

    return {"label": label, "probability_normal": probability_normal}
