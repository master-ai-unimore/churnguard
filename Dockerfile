# Immagine del servizio di predizione ChurnGuard.
#
# L'immagine è AUTOSUFFICIENTE: il modello champion viene esportato dal registry
# prima della build e cotto dentro l'immagine. Stesso codice + stesso modello +
# stesse dipendenze = stesso comportamento, ovunque giri.
#
#   uv run mlflow artifacts download -u models:/churnguard@champion -d artefatti/champion
#   docker build -t churnguard .
#   docker run --rm -p 8000:8000 churnguard

FROM ghcr.io/astral-sh/uv:python3.14-bookworm-slim

WORKDIR /app

# Prima solo i file di lock: il layer (costoso) delle dipendenze si ricostruisce
# soltanto quando cambiano le dipendenze, non a ogni modifica del codice.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

# Poi il codice (layer economico, cambia spesso)
COPY src/ src/
RUN uv sync --frozen --no-dev

# Infine il modello champion, esportato dal registry al momento della build
COPY artefatti/champion/ modello/

ENV CHURNGUARD_MODELLO=/app/modello \
    CHURNGUARD_HOST=0.0.0.0

EXPOSE 8000
CMD ["uv", "run", "--frozen", "--no-dev", "servi"]
