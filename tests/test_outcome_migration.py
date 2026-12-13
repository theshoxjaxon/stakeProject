"""The data migration that rewrites legacy 'home'/'draw'/'away' outcomes to H/D/A."""

from __future__ import annotations

import importlib.util
from datetime import datetime
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from src.models import Base, Bet, Match, Prediction

_MIGRATION = (
    Path(__file__).resolve().parents[1]
    / "alembic" / "versions" / "a7c3d9e1b2f4_normalize_outcome_codes.py"
)  # fmt: skip


def _load():
    spec = importlib.util.spec_from_file_location("normalize_outcome_codes", _MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def conn():
    eng = create_engine("sqlite:///:memory:", poolclass=StaticPool)
    Base.metadata.create_all(
        eng, tables=[Match.__table__, Prediction.__table__, Bet.__table__]
    )
    with eng.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO matches (id, date, home_team, away_team, status) "
                "VALUES ('m', :d, 'A', 'B', 'completed')"
            ),
            {"d": datetime(2026, 1, 1)},
        )
        yield connection


def _insert(conn, pid, selection, outcome):
    conn.execute(
        text(
            "INSERT INTO predictions (id, match_id, created_at, home_prob, draw_prob, "
            "away_prob, recommended_selection, recommended_stake_percent, "
            "recommended_stake_amount, actual_outcome, profit, result_settled) "
            "VALUES (:i, 'm', :d, .5, .3, .2, :s, 0, 0, :o, 0, 1)"
        ),
        {"i": pid, "d": datetime(2026, 1, 1), "s": selection, "o": outcome},
    )


def _rows(conn):
    return conn.execute(
        text(
            "SELECT id, recommended_selection, actual_outcome FROM predictions ORDER BY id"
        )
    ).all()


def test_legacy_rows_are_rewritten_canonical_rows_kept_junk_and_nulls_untouched(
    conn,
) -> None:
    _insert(conn, 1, "home", "home")
    _insert(conn, 2, "draw", "away")
    _insert(conn, 3, "H", "D")  # already canonical
    _insert(conn, 4, " Away ", "HOME")  # whitespace / case
    _insert(conn, 5, None, None)
    _insert(conn, 6, "banana", "1")  # neither form: not ours to touch
    conn.execute(
        text(
            "INSERT INTO bets (id, prediction_id, placed_at, selection, odds, stake_amount, "
            "stake_percent, status, profit) VALUES (1, 1, :d, 'home', 2.0, 10, 1, 'pending', 0), "
            "(2, 2, :d, 'D', 3.0, 10, 1, 'pending', 0)"
        ),
        {"d": datetime(2026, 1, 1)},
    )

    _load()._normalize(conn)

    assert _rows(conn) == [
        (1, "H", "H"), (2, "D", "A"), (3, "H", "D"), (4, "A", "H"),
        (5, None, None), (6, "banana", "1"),
    ]  # fmt: skip
    assert conn.execute(
        text("SELECT selection FROM bets ORDER BY id")
    ).scalars().all() == ["H", "D"]


def test_the_migration_is_idempotent(conn) -> None:
    _insert(conn, 1, "home", "away")
    module = _load()
    module._normalize(conn)
    first = _rows(conn)
    module._normalize(conn)

    assert _rows(conn) == first == [(1, "H", "A")]


def test_the_migration_chain_has_one_head_after_the_schema_migration() -> None:
    module = _load()

    assert module.down_revision == "061f399509fd"
    assert module.revision == "a7c3d9e1b2f4"
