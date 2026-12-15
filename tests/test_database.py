"""src/database.py: the engine's pool settings, and init_db's alembic-head check."""

from __future__ import annotations

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text

from src.database import ALEMBIC_INI, SchemaNotAtHead, get_engine, init_db


def _head() -> str:
    return ScriptDirectory.from_config(Config(str(ALEMBIC_INI))).get_current_head()


def _db(tmp_path, revision: str | None) -> str:
    url = f"sqlite:///{tmp_path / 'app.db'}"
    if revision is not None:
        engine = create_engine(url)
        with engine.begin() as conn:
            conn.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32))"))
            conn.execute(
                text("INSERT INTO alembic_version VALUES (:r)"), {"r": revision}
            )
        engine.dispose()
    return url


def test_engines_ping_and_recycle_their_connections():
    engine = get_engine("sqlite://")
    assert engine.pool._pre_ping is True
    assert engine.pool._recycle == 300


def test_a_database_at_the_head_gives_an_engine(tmp_path):
    engine = init_db(_db(tmp_path, _head()))
    with engine.connect() as conn:
        assert conn.execute(text("SELECT 1")).scalar() == 1


def test_a_never_migrated_database_is_refused_and_left_empty(tmp_path):
    url = _db(tmp_path, None)

    with pytest.raises(SchemaNotAtHead, match="alembic upgrade head"):
        init_db(url)

    # the old create_all() would have built every table here
    assert inspect(create_engine(url)).get_table_names() == []


def test_a_database_behind_the_head_is_refused(tmp_path):
    with pytest.raises(SchemaNotAtHead, match="a1b2c3"):
        init_db(_db(tmp_path, "a1b2c3"))


def test_the_error_names_both_revisions(tmp_path):
    with pytest.raises(SchemaNotAtHead) as exc:
        init_db(_db(tmp_path, "a1b2c3"))
    assert "a1b2c3" in str(exc.value) and _head() in str(exc.value)
