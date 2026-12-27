# syntax=docker/dockerfile:1
ARG PYTHON_VERSION
FROM python:${PYTHON_VERSION}-slim

# Standard OCI Image Annotations (https://opencontainers.org)
LABEL org.opencontainers.image.title="goodwoolf" \
      org.opencontainers.image.description="GoodWoolf Core runtime image" \
      org.opencontainers.image.source="https://github.com/GoodWoolf-AI/GoodWoolf.core" \
      org.opencontainers.image.licenses="MIT"

# Install system packages
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends procps \
    && rm -rf /var/lib/apt/lists/*

# Copy the uv binary
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Configure uv to install into system Python
ENV UV_PROJECT_ENVIRONMENT="/usr/local" \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /goodwoolf

# Copy project metadata and source into ./install/
COPY pyproject.toml uv.lock .python-version README.md ./install/
COPY src/ ./install/src/

# Install dependencies + project + `cpu` extra into /usr/local, then clean ./install
RUN uv sync --project ./install \
    --frozen --no-cache --no-dev --no-editable \
    --extra cpu \
    && rm -rf ./install

# Run as non-root user (OCI / container security best practice)
RUN useradd --create-home --shell /bin/bash user
USER user

CMD ["sleep", "infinity"]
