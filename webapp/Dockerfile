# The web game's container. Build it from the staged folder, not from the repository:
#   uv run --locked --extra cpu python scripts/stage_webapp.py --out build/webapp
# (webapp/README.md, section 2b, deploys it to Cloud Run).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    WEB_GAME_ROOT=/app

WORKDIR /app

# Only FastAPI and uvicorn, pinned with hashes (made by `uv export --only-group web`).
COPY requirements.txt .
RUN pip install --no-cache-dir --require-hashes -r requirements.txt

COPY . /app

# The server needs no write access, so it runs as an unprivileged user.
RUN useradd --no-create-home --shell /usr/sbin/nologin appuser
USER appuser

# Cloud Run sets PORT; 8080 is its default.
CMD exec uvicorn --factory web_game.app:app_from_env --host 0.0.0.0 --port ${PORT:-8080}
