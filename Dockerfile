# The API image: ONNX Runtime + FastAPI only (no PyTorch). The model is not baked in:
#   docker build -t inboxsignal .
#   docker run -p 8000:8000 -v "$PWD/models/serve:/models:ro" inboxsignal
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1 PYTHONUNBUFFERED=1 \
    INBOXSIGNAL_MODEL_DIR=/models

COPY pyproject.toml README.md ./
COPY src ./src
RUN uv pip install --system ".[serve]"

RUN useradd --create-home app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "inboxsignal.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
