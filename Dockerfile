FROM python:3.10-slim

WORKDIR /app

# Runtime dependencies only (see requirements.txt; dev tools in requirements-dev.txt).
COPY requirements.txt .
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir -r requirements.txt

# App code + exported model artifacts. features.py is imported by the unpickled pipeline.
COPY app.py features.py ./
COPY models ./models

EXPOSE 8000

# API key is passed at runtime (-e API_KEY=...); never baked into the image.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
