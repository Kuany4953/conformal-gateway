FROM python:3.13-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir .

ENV GATEWAY_ARTIFACT_DIR=/app/artifacts \
    GATEWAY_ENGINE=mock
RUN mkdir -p /app/artifacts

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8080/healthz')"

CMD ["uvicorn", "gateway.server:app", "--host", "0.0.0.0", "--port", "8080"]
