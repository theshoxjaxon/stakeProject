"""pg_dump the database and upload it to S3-compatible storage (R2, B2, Tigris, S3, ...).

All settings come from environment variables:

    BACKUP_S3_BUCKET             required to run
    BACKUP_S3_ACCESS_KEY_ID      required to run
    BACKUP_S3_SECRET_ACCESS_KEY  required to run
    BACKUP_S3_ENDPOINT_URL       optional (omit for AWS S3)
    BACKUP_S3_REGION             optional
    BACKUP_S3_PREFIX             optional key prefix, default "backups/"

If any required one is missing the backup is SKIPPED with a WARNING and the exit code is
0, so a project without storage yet still runs its daily job. A configured backup that
fails (pg_dump, upload) exits 1. Retention is the bucket's lifecycle rule, not this script.

The database password never appears on a command line: it is passed to pg_dump through
PGPASSWORD. The dump is a custom-format archive (`pg_restore` reads it).
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy.engine import make_url

log = logging.getLogger("backup_db")
REQUIRED = (
    "BACKUP_S3_BUCKET",
    "BACKUP_S3_ACCESS_KEY_ID",
    "BACKUP_S3_SECRET_ACCESS_KEY",
)


def missing_settings(env=os.environ) -> list[str]:
    return [name for name in REQUIRED if not env.get(name, "").strip()]


def pg_env(database_url: str, base: dict[str, str]) -> dict[str, str]:
    """libpq settings for pg_dump, from a SQLAlchemy URL."""
    url = make_url(database_url)
    env = {**base, "PGHOST": url.host or "", "PGDATABASE": url.database or ""}
    if url.port:
        env["PGPORT"] = str(url.port)
    if url.username:
        env["PGUSER"] = url.username
    if url.password:
        env["PGPASSWORD"] = url.password
    if "sslmode" in url.query:
        env["PGSSLMODE"] = str(url.query["sslmode"])
    return env


def object_key(prefix: str, now: datetime) -> str:
    prefix = prefix.strip("/")
    name = f"stakeproject-{now.strftime('%Y%m%dT%H%M%SZ')}.dump"
    return f"{prefix}/{name}" if prefix else name


def make_client(env=os.environ):
    import boto3  # imported here: the API and the tests do not need it

    return boto3.client(
        "s3",
        endpoint_url=env.get("BACKUP_S3_ENDPOINT_URL") or None,
        region_name=env.get("BACKUP_S3_REGION") or None,
        aws_access_key_id=env["BACKUP_S3_ACCESS_KEY_ID"],
        aws_secret_access_key=env["BACKUP_S3_SECRET_ACCESS_KEY"],
    )


def run_backup(env=os.environ, now: datetime | None = None, client=None) -> int:
    missing = missing_settings(env)
    if missing:
        log.warning("backup SKIPPED: %s not set", ", ".join(missing))
        return 0
    database_url = env.get("DATABASE_URL", "")
    if not database_url:
        log.error("backup FAILED: DATABASE_URL is not set")
        return 1

    key = object_key(
        env.get("BACKUP_S3_PREFIX", "backups/"), now or datetime.now(timezone.utc)
    )
    with tempfile.TemporaryDirectory() as tmp:
        dump = Path(tmp) / "db.dump"
        result = subprocess.run(
            ["pg_dump", "--format=custom", "--no-owner", "--file", str(dump)],
            env=pg_env(database_url, dict(env)),
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            # pg_dump's stderr names the problem (e.g. a server/client version mismatch)
            # and never contains the password.
            log.error(
                "backup FAILED: pg_dump exit %d: %s",
                result.returncode,
                result.stderr.strip(),
            )
            return 1
        size = dump.stat().st_size
        try:
            (client or make_client(env)).upload_file(
                str(dump), env["BACKUP_S3_BUCKET"], key
            )
        except (
            Exception
        ) as exc:  # boto raises many types; the job just needs to fail loudly
            log.error(
                "backup FAILED: upload of %s: %s: %s", key, type(exc).__name__, exc
            )
            return 1
    log.info("backup ok: %s (%d bytes)", key, size)
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    sys.exit(run_backup())
