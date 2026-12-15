# One image for both Railway app services (the API and the daily cron job); each service
# only differs in its start command (see DEPLOY.md).
FROM python:3.11-slim-bookworm

# pg_dump must be the same major version as the server it dumps (it refuses an older
# client). Railway's Postgres major is a service-level choice: if it is not 16, set a
# PG_MAJOR variable on the services and Railway passes it in as this build arg.
ARG PG_MAJOR=16

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl gnupg \
 && install -d /usr/share/postgresql-common/pgdg \
 && curl -fsSL -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc \
        https://www.postgresql.org/media/keys/ACCC4CF8.asc \
 && echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] https://apt.postgresql.org/pub/repos/apt bookworm-pgdg main" \
        > /etc/apt/sources.list.d/pgdg.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends "postgresql-client-${PG_MAJOR}" \
 && apt-get purge -y --auto-remove curl gnupg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app

# Default = the API. Railway's service start command overrides it (the cron service runs
# `python scripts/daily_job.py`). --no-proxy-headers is mandatory, see DOCUMENTATION.md.
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000} --no-proxy-headers"]
