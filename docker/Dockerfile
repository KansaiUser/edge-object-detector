# syntax=docker/dockerfile:1
#
# Detector image for linux/amd64 (PC) and linux/arm64 (Raspberry Pi 4/5, 64-bit OS).
#
#   docker build -f docker/Dockerfile -t edge-object-detector .
#
# Contains the detector and its locked runtime dependencies (ONNX Runtime, headless
# OpenCV, paho-mqtt). No PyTorch, no Ultralytics, no model files: models are exported on a
# PC (tools/export_model.py) and mounted at /app/models.

ARG PYTHON_VERSION=3.11

# --- build: install the locked dependencies into a self-contained virtual environment ---
FROM python:${PYTHON_VERSION}-slim-bookworm AS build

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never

WORKDIR /src
# Dependencies first, so this layer is reused when only the source code changes.
COPY pyproject.toml uv.lock ./
RUN uv venv /opt/venv \
 && uv export --frozen --no-dev --no-emit-project --no-hashes --extra onnx --extra headless \
        -o /tmp/requirements.txt \
 && uv pip install --python /opt/venv --no-cache -r /tmp/requirements.txt

COPY README.md LICENSE ./
COPY src ./src
RUN uv pip install --python /opt/venv --no-cache --no-deps .

# --- runtime ---
FROM python:${PYTHON_VERSION}-slim-bookworm

LABEL org.opencontainers.image.title="edge-object-detector" \
      org.opencontainers.image.description="YOLO26 object detector publishing over MQTT" \
      org.opencontainers.image.licenses="AGPL-3.0-only"

# Non-root user. Camera access comes from the host's 'video' group, added at run time
# (compose: group_add), because its numeric id can differ between machines.
RUN groupadd --system --gid 10001 edgedet \
 && useradd --system --uid 10001 --gid edgedet --home-dir /app --shell /usr/sbin/nologin edgedet \
 && mkdir -p /app/models /app/media \
 && chown edgedet:edgedet /app

COPY --from=build /opt/venv /opt/venv

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
USER edgedet

# Default model path (models/yolo26n-640.onnx) resolves to /app/models.
ENTRYPOINT ["edgedet"]
CMD ["run"]
