"""DATABASE_URL: a bare postgresql:// URL means psycopg2 (SQLAlchemy 2.1 would pick psycopg 3)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from src.config import normalize_database_url

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("scheme", ["postgresql", "postgres"])
def test_a_bare_scheme_gets_psycopg2(scheme):
    out = normalize_database_url(
        f"{scheme}://u:pw@host.internal:5432/db?sslmode=require"
    )
    assert out == "postgresql+psycopg2://u:pw@host.internal:5432/db?sslmode=require"


def test_a_password_with_special_characters_survives():
    out = normalize_database_url("postgresql://u:p%40ss%2Fw%3Ard@h/db")
    assert out == "postgresql+psycopg2://u:p%40ss%2Fw%3Ard@h/db"


@pytest.mark.parametrize(
    "url",
    [
        "postgresql+psycopg2://u:pw@h/db",
        "postgresql+psycopg://u:pw@h/db",  # an explicit choice is respected
    ],
)
def test_an_explicit_driver_is_left_alone(url):
    assert normalize_database_url(url) == url


@pytest.mark.parametrize("url", ["sqlite:///x.db", "mysql://u:p@h/db"])
def test_other_databases_are_refused(url):
    with pytest.raises(ValueError, match="postgresql"):
        normalize_database_url(url)


def test_the_config_and_the_alembic_env_both_use_it():
    code = (
        "import src.config as c, importlib.util as u;"
        "print(c.DATABASE_URL);"
        "s=u.spec_from_file_location('env','alembic/env.py');"
        "print(open('alembic/env.py').read().count('normalize_database_url'))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
        env={"PATH": "/usr/bin:/bin", "DATABASE_URL": "postgresql://u:pw@h/db"},
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    url, uses = proc.stdout.split()
    assert url == "postgresql+psycopg2://u:pw@h/db" and int(uses) >= 1
