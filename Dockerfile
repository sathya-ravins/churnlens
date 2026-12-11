# One image for the API and the weekly drift job; the drift task overrides the command.
FROM python:3.12-slim-bookworm AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

FROM python:3.12-slim-bookworm
# LightGBM links against the GNU OpenMP runtime, which slim images leave out. The
# upgrade pulls Debian security fixes released after the base image was built; without
# it trivy finds 16 fixable HIGH CVEs (util-linux, glibc, zlib, zstd, PAM).
RUN apt-get update \
    && apt-get upgrade -y \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
COPY --from=build /opt/venv /opt/venv
WORKDIR /app
COPY src ./src
ENV PATH="/opt/venv/bin:$PATH" PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 MLFLOW_DISABLE_AGENT_HINT=1
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"]
CMD ["uvicorn", "--factory", "churnlens.serving:app_from_env", "--host", "0.0.0.0", "--port", "8000"]
