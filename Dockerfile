# The API image: ONNX Runtime + FastAPI only (no PyTorch). The model is not baked in:
#   docker build -t inboxsignal .
#   docker run -p 8000:8000 -v "$PWD/models/serve:/models:ro" inboxsignal

# Stage 1: build a virtual environment with uv
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1
COPY pyproject.toml README.md ./
COPY src ./src
RUN uv venv /venv && uv pip install --python /venv/bin/python ".[serve]"

# Stage 2: only the environment, no build tools
FROM python:3.12-slim
COPY --from=build /venv /venv
ENV PATH=/venv/bin:$PATH PYTHONUNBUFFERED=1 INBOXSIGNAL_MODEL_DIR=/models
RUN useradd --create-home app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "inboxsignal.serve.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
