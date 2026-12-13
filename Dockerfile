# syntax=docker/dockerfile:1

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/app \
    CHROMA_PERSIST_DIR=/app/chroma_db \
    AUTOLOAD_SAMPLES=true \
    LLM_PROVIDER=offline \
    ANONYMIZED_TELEMETRY=false

WORKDIR /app

# Runtime user (the app never needs root).
RUN groupadd --system app && useradd --system --gid app --create-home --home-dir /app app

COPY requirements.txt requirements-full.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements-full.txt

COPY --chown=app:app . .

RUN mkdir -p /app/chroma_db && chown -R app:app /app

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=6s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=5)" || exit 1

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
