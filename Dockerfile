# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

# NUMBA_CPU_NAME=generic keeps the baked-in machine code valid on any x86-64 host
# (about 4% slower than host-tuned code; the cache would otherwise be
# invalidated whenever the image runs on a different CPU model).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NUMBA_CACHE_DIR=/opt/numba-cache \
    NUMBA_CPU_NAME=generic \
    GBJIT_DATA_DIR=/data

RUN useradd --create-home --uid 1000 gbjit \
 && mkdir -p /data /opt/numba-cache \
 && chown gbjit /data /opt/numba-cache

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[service]"

USER gbjit

# Compile the emulator core at build time and bake the machine code into the
# image, so the first request does not pay the ~20 s JIT compile.
RUN python -c "import gbjit; print(f'warmup compiled in {gbjit.warmup():.1f}s')"

VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=2)"

CMD ["gbjit", "serve", "--host", "0.0.0.0", "--port", "8000", "--data-dir", "/data"]
