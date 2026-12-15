"""Database engine helpers for the football prediction system."""

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from src.config import DATABASE_URL

ALEMBIC_INI = Path(__file__).resolve().parent.parent / "alembic.ini"


def get_engine(database_url: str = DATABASE_URL):
    """Create and return a SQLAlchemy engine for the configured PostgreSQL database.

    ``pool_pre_ping`` tests a pooled connection before handing it out and
    ``pool_recycle`` retires it after 5 minutes: managed Postgres (Railway, Neon, ...)
    and the proxies in front of it drop idle connections, and a stale one would
    otherwise surface as a failed first request or a failed cron step.
    """
    return create_engine(database_url, echo=False, pool_pre_ping=True, pool_recycle=300)


SessionLocal = sessionmaker(bind=get_engine())


@contextmanager
def get_session() -> Iterator[Session]:
    """Context-managed session bound to the default engine."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


class SchemaNotAtHead(RuntimeError):
    """The database is not at the code's alembic head."""


def init_db(database_url: str = DATABASE_URL):
    """Return an engine for a database that is at the alembic head, else raise.

    The schema is owned by alembic (``alembic upgrade head``, a deploy step); this used
    to ``create_all()``, which silently built a half-migrated schema that alembic then
    could not upgrade (no citext extension, no alembic_version, no data migrations).
    """
    engine = get_engine(database_url)
    head = ScriptDirectory.from_config(Config(str(ALEMBIC_INI))).get_current_head()
    with engine.connect() as connection:
        current = MigrationContext.configure(connection).get_current_revision()
    if current != head:
        engine.dispose()
        raise SchemaNotAtHead(
            f"database schema is at revision {current or 'none (never migrated)'}, "
            f"the code expects {head}: run `alembic upgrade head` first"
        )
    return engine
