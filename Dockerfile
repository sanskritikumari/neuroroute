# NeuroRoute: one image for the API (api.py) and the dashboard (app.py), in mock mode by default.
#
#   docker compose up --build            # API on :8000, dashboard on :8501 (see docker-compose.yml)
#   docker build -t neuroroute .         # just the image
#
# Mock mode (LLM_PROVIDER=mock) needs no API keys and makes no network calls: every model answer, cost and latency
# comes from the deterministic simulator and is labelled SIMULATED. To use the real APIs, run with
# LLM_PROVIDER=live and GROQ_API_KEY / GEMINI_API_KEY in the environment (never bake keys into the image).
#
# chromadb is left out (as in CI): retrieval uses the deterministic TF-IDF index, the image stays small and nothing
# downloads an embedding model at start-up. The semantic cache uses its built-in hashing embedder for the same reason.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    LLM_PROVIDER=mock \
    RAG_BACKEND=tfidf \
    SEMANTIC_CACHE_EMBEDDER=hash \
    MPLBACKEND=Agg

# Tesseract for the receipt-photo (OCR) example; everything else is pip.
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY requirements.txt .
RUN grep -v '^chromadb' requirements.txt > /tmp/requirements.txt \
 && pip install -r /tmp/requirements.txt \
 && rm /tmp/requirements.txt

COPY . .

# Run as a normal user; it writes logs/, cache/ and learned thresholds under /app.
RUN useradd --create-home --uid 1000 neuroroute \
 && mkdir -p logs cache \
 && chown -R neuroroute:neuroroute /app
USER neuroroute

EXPOSE 8000 8501

# Default: the API. docker-compose.yml runs the dashboard from the same image with another command.
CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
