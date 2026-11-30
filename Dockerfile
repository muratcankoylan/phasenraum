# syntax=docker/dockerfile:1
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    PHASENRAUM_GL_BACKEND=egl \
    HOST=0.0.0.0 \
    PORT=8080 \
    PHASENRAUM_STUDIO_JOBS_DIR=/tmp/phasenraum_studio_jobs \
    PHASENRAUM_STUDIO_MAX_JOBS=12

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    libegl1 \
    libegl-mesa0 \
    libgl1 \
    libgl1-mesa-dri \
    libgles2 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /uvx /usr/local/bin/

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY phasenraum ./phasenraum
COPY player ./player
COPY scripts/serve_player.py ./scripts/serve_player.py

ARG INSTALL_TINKER=1
RUN if [ "$INSTALL_TINKER" = "1" ]; then \
      uv sync --frozen --no-dev --extra tinker; \
    else \
      uv sync --frozen --no-dev; \
    fi

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /tmp/phasenraum_studio_jobs \
    && chown -R appuser:appuser /app /tmp/phasenraum_studio_jobs

USER appuser

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["/app/.venv/bin/python", "-c", "import os, urllib.request; p = (os.environ.get('PORT') or '8080').strip(); urllib.request.urlopen(f'http://127.0.0.1:{p}/healthz', timeout=3)"]

CMD ["/app/.venv/bin/python", "-u", "scripts/serve_player.py"]
