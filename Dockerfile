FROM docker.io/library/ubuntu:24.04

# Prevent interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive

# Install Python, git, curl, and certificates
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    vim \
    git \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install uv globally so any user (root or ubuntu) can access it
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

WORKDIR /workspace

# Set up workspace and environment variables
ENV HOST_HOME=/workspace \
    GOODWOOLF_DATA=/workspace/data \
    GOODWOOLF_MODELS=/workspace/models \
    UV_PYTHON_INSTALL_DIR=/opt/uv/python

RUN mkdir -p /opt/goodwoolf /opt/uv/python

# Install project dependencies
COPY pyproject.toml /opt/goodwoolf/
COPY .python-version /opt/goodwoolf/
COPY uv.lock /opt/goodwoolf/
RUN uv sync --project /opt/goodwoolf/ --frozen --inexact --no-install-project --extra cpu \
    && chmod -R a+rX /opt/uv/python

# Install project
COPY README.md /opt/goodwoolf/
COPY src/ /opt/goodwoolf/src/
RUN uv sync --project /opt/goodwoolf --frozen --inexact --extra cpu # --no-editable

# Activate env in bash
RUN echo 'source /opt/goodwoolf/.venv/bin/activate' >> /home/ubuntu/.bashrc

# Keep container running by default (useful for podman exec)
CMD ["sleep", "infinity"]
