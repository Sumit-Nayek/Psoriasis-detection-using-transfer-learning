---
name: deploy-model
description: Build and run the psoriasis classifier as a FastAPI inference service, locally or via Docker. Use when the user asks to deploy, serve, containerize, or expose the psoriasis model as an API.
---

Deploy the trained psoriasis classifier as a REST API.

## Local (no Docker)

1. `pip install -r requirements.txt`
2. `MODEL_PATH=path/to/model.keras uvicorn src.serve:app --host 0.0.0.0 --port 8000`
3. Test: `curl -F file=@patch.jpg http://localhost:8000/predict`

## Docker

1. `docker build -t psoriasis-api .`
2. `docker run -p 8000:8000 -v <path-to-model.keras>:/app/model.keras -e MODEL_PATH=/app/model.keras psoriasis-api`
3. Test the same `/predict` and `/health` endpoints as above.

The model file is intentionally NOT baked into the image — mount it at runtime via `-v` so a retrained model can be swapped without rebuilding.
