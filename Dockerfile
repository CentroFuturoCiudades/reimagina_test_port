# syntax=docker/dockerfile:1
# Lyra (API y workers) con el plugin reimagina-test-port, en una sola imagen.
#   docker build -t reimagina-lyra:$(uv version --short) .
# La misma imagen corre la API y los workers (ver docs/deployment.md).
# Lyra main no publica imagen: se instala desde el commit que fija pyproject.toml
# (extra `server`), con las versiones exactas de uv.lock.
ARG PYTHON_IMAGE=python:3.11-slim
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.6

FROM ${UV_IMAGE} AS uv

FROM ${PYTHON_IMAGE} AS builder
ENV PYTHONDONTWRITEBYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/app/.venv
# git: Lyra viene de su repositorio; build-essential por si algún paquete no
# trae wheel para linux/amd64; nodejs y npm para instalar osm2streets (wasm), de abajo.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential git nodejs npm \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
# Primero solo las dependencias, para reusar la capa cuando cambia el código.
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    uv sync --locked --no-dev --no-editable --extra server --no-install-project
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=.,target=/src,rw \
    npm ci --omit=dev --no-audit --no-fund \
        --prefix /src/src/reimagina_test_port/ingestion/osm2streets \
    && uv sync --locked --no-dev --no-editable --extra server \
    && find /app/.venv -type d -name "__pycache__" -prune -exec rm -rf {} +

FROM ${PYTHON_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/app/.venv PATH="/app/.venv/bin:$PATH"
# rasterio's wheel (baseline) links libexpat, which python:slim lacks. Node runs
# osm2streets (wasm) for reimagina_baseline_streets (ingestion/street_geometry.py).
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libexpat1 nodejs \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /app/.venv /app/.venv
WORKDIR /app
# El plugin importa, Lyra lo encuentra por su entry point y cargan los módulos
# con dependencias nativas (pandana, rasterio).
RUN python -c "import reimagina_test_port.plugin" \
    && python -c "from importlib.metadata import entry_points; names = {e.dist.name for e in entry_points(group='lyra.plugins')}; assert 'reimagina-test-port' in names, names" \
    && python -c "from reimagina_test_port.ingestion import street_geometry as s; assert s.available(), 'osm2streets'" \
    && python -c "import reimagina_test_port.indicators.accessibility.model, reimagina_test_port.ingestion.baseline" \
    && python -c "import lyra.server.main, lyra.server.worker_launcher" \
    && python -m reimagina_test_port.defaults
# Datos durables (resultados en SQLite, config) en /lyra_data, compartido por API
# y workers.
RUN mkdir -p /lyra_data/config /lyra_data/secrets /lyra_data/cache/jobs /lyra_data/logs
VOLUME /lyra_data
EXPOSE 5219
# Writes LYRA_TOML (Container Apps secret) to /lyra_data/config/lyra.toml.
COPY --chmod=755 docker/entrypoint.sh /app/entrypoint.sh
ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["python", "-m", "lyra.server.main"]
