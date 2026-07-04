FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/

# Model is intentionally NOT baked into the image -- mount it at runtime
# (docker run -v <path-to-model.keras>:/app/model.keras) so a retrained
# model can be swapped without rebuilding.
ENV MODEL_PATH=/app/model.keras

EXPOSE 8000
CMD ["uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "8000"]
