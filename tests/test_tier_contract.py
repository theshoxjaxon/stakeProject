"""Layer 2: tier contract — what each plan must NOT see, at the HTTP layer.

test_serializers.py proves the serializer's logic; these prove no route hands
a caller more than the serializer allows, and that nothing leaks through a
side door (raw column names, sort order).
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone

import pytest

# The betting advice derived from the model. Off for launch (BETTING_FIELDS_ENABLED
# defaults to false): NO tier sees these. When switched on, pro and max do.
BETTING_FIELDS = {
    "fair_probabilities",
    "edge_percent",
    "recommended_selection",
    "kelly_stake_percent",
}
PREMIUM_ONLY = {"model_version", "feature_breakdown", "settlement"}
# Fields inside `settlement` — max-only wherever they appear.
SETTLEMENT_KEYS = {"result_settled", "actual_outcome", "settled_at"}
# Also inside `settlement`, but they describe a staked bet: same switch as BETTING_FIELDS.
STAKE_KEYS = {"was_win", "profit"}
# Raw DB columns: no plan may ever see these names — the serializer renames/reshapes.
NEVER_EXPOSED = {
    "market_home", "market_draw", "market_away",
    "fair_home", "fair_draw", "fair_away",
    "edge_home", "edge_draw", "edge_away",
    "home_prob", "draw_prob", "away_prob",
    "recommended_stake_amount", "recommended_stake_percent", "edge_used", "created_at",
}  # fmt: skip


def _keys(node) -> set[str]:
    """Every dict key anywhere in a JSON tree."""
    if isinstance(node, dict):
        return set(node) | {k for v in node.values() for k in _keys(v)}
    if isinstance(node, list):
        return {k for v in node for k in _keys(v)}
    return set()


def _seed_settled_prediction(
    client, *, kickoff_hours_ago: float, profit: float, tag: str
):
    from src.models import Match, Prediction

    with client.test_sessionmaker() as session:
        match_id = str(uuid.uuid4())
        kickoff = datetime.now(timezone.utc) - timedelta(hours=kickoff_hours_ago)
        session.add(
            Match(
                id=match_id,
                date=kickoff,
                home_team=f"Home {tag}",
                away_team=f"Away {tag}",
                status="completed",
                home_score=2,
                away_score=1,
                sport_key="soccer_epl",
            )
        )
        prediction = Prediction(
            match_id=match_id,
            kickoff=kickoff.replace(tzinfo=None),
            league="soccer_epl",
            home_prob=0.5, draw_prob=0.3, away_prob=0.2,
            market_home=2.1, market_draw=3.4, market_away=4.0,
            fair_home=2.0, fair_draw=3.5, fair_away=5.0,
            edge_home=0.06, edge_draw=-0.01, edge_away=-0.02,
            recommended_selection="home",
            recommended_stake_percent=3.5,
            recommended_stake_amount=35.0,
            edge_used=0.06,
            actual_outcome="home",
            was_win=True,
            profit=profit,
            result_settled=True,
            settled_at=datetime.now(timezone.utc).replace(tzinfo=None),
        )  # fmt: skip
        session.add(prediction)
        session.commit()
        return prediction.id


def _bodies(client, auth_headers, plan):
    """The prediction as served by every route that serves predictions."""
    pid = _seed_settled_prediction(client, kickoff_hours_ago=48, profit=99.0, tag="A")
    headers = auth_headers(plan)
    by_id = client.get(f"/v1/predictions/{pid}", headers=headers)
    history = client.get("/history", headers=headers)
    assert by_id.status_code == 200 and history.status_code == 200
    assert len(history.json()["items"]) == 1
    return {"/v1/predictions/{id}": by_id.json(), "/history": history.json()["items"]}


@pytest.mark.parametrize("route", ["/v1/predictions/{id}", "/history"])
def test_free_sees_neither_pro_nor_max_fields(client, auth_headers, route):
    keys = _keys(_bodies(client, auth_headers, "free")[route])

    assert not keys & BETTING_FIELDS
    assert not keys & PREMIUM_ONLY
    assert not keys & SETTLEMENT_KEYS
    assert not keys & NEVER_EXPOSED


@pytest.fixture()
def betting_fields_on(monkeypatch):
    monkeypatch.setattr("src.config.BETTING_FIELDS_ENABLED", True)


@pytest.mark.parametrize("plan", ["free", "pro", "max"])
@pytest.mark.parametrize("route", ["/v1/predictions/{id}", "/history"])
def test_no_tier_sees_betting_fields_by_default(client, auth_headers, plan, route):
    """Launch default (BETTING_FIELDS_ENABLED unset): not even max gets the advice."""
    from src import config

    assert config.BETTING_FIELDS_ENABLED is False
    body = json.dumps(_bodies(client, auth_headers, plan)[route], default=str)

    assert not _keys(json.loads(body)) & (BETTING_FIELDS | STAKE_KEYS)
    assert "kelly" not in body and "edge_percent" not in body


@pytest.mark.parametrize("route", ["/v1/predictions/{id}", "/history"])
def test_pro_has_no_max_fields_and_no_raw_columns(client, auth_headers, route):
    keys = _keys(_bodies(client, auth_headers, "pro")[route])

    assert not keys & PREMIUM_ONLY
    assert not keys & SETTLEMENT_KEYS
    assert not keys & NEVER_EXPOSED


@pytest.mark.parametrize("route", ["/v1/predictions/{id}", "/history"])
def test_max_keeps_settlement_and_model_version_without_betting_fields(
    client, auth_headers, route
):
    keys = _keys(_bodies(client, auth_headers, "max")[route])

    assert PREMIUM_ONLY | SETTLEMENT_KEYS <= keys
    assert not keys & (BETTING_FIELDS | STAKE_KEYS)
    assert not keys & NEVER_EXPOSED


@pytest.mark.parametrize("route", ["/v1/predictions/{id}", "/history"])
def test_with_the_flag_on_pro_gets_betting_fields_but_no_max_fields(
    client, auth_headers, betting_fields_on, route
):
    keys = _keys(_bodies(client, auth_headers, "pro")[route])

    assert BETTING_FIELDS <= keys
    assert not keys & PREMIUM_ONLY
    assert not keys & (SETTLEMENT_KEYS | STAKE_KEYS)
    assert not keys & NEVER_EXPOSED


@pytest.mark.parametrize("route", ["/v1/predictions/{id}", "/history"])
def test_with_the_flag_on_max_has_everything(
    client, auth_headers, betting_fields_on, route
):
    keys = _keys(_bodies(client, auth_headers, "max")[route])

    assert BETTING_FIELDS | PREMIUM_ONLY | SETTLEMENT_KEYS | STAKE_KEYS <= keys
    assert not keys & NEVER_EXPOSED


@pytest.mark.parametrize("route", ["/v1/predictions/{id}", "/history"])
def test_with_the_flag_on_free_still_gets_no_betting_fields(
    client, auth_headers, betting_fields_on, route
):
    assert not _keys(_bodies(client, auth_headers, "free")[route]) & BETTING_FIELDS


@pytest.mark.parametrize("plan", ["free", "pro"])
def test_free_and_pro_history_never_reveal_bet_profit_or_win(
    client, auth_headers, plan
):
    """A settled, winning, profitable bet — below max the caller learns the match
    result and whether the MODEL was right (track record), but never the bet's
    was_win or profit."""
    _seed_settled_prediction(client, kickoff_hours_ago=48, profit=12345.0, tag="B")

    body = client.get("/history", headers=auth_headers(plan)).text

    assert "12345" not in body
    assert "was_win" not in body
    assert "profit" not in body


# Track-record fields: every tier, both routes that serve predictions.
TRACK_RECORD = {
    "score", "result", "predicted_outcome", "predicted_probability", "prediction_correct",
}  # fmt: skip


@pytest.mark.parametrize("plan", ["free", "pro", "max"])
@pytest.mark.parametrize("route", ["/v1/predictions/{id}", "/history"])
def test_every_tier_gets_the_track_record_fields(client, auth_headers, plan, route):
    body = _bodies(client, auth_headers, plan)[route]
    row = body[0] if isinstance(body, list) else body

    assert TRACK_RECORD <= set(row)
    assert row["score"] == {"home": 2, "away": 1}
    assert row["result"] == "H"  # actual_outcome "home"
    assert row["predicted_outcome"] == "H"  # home_prob 0.5 is the highest
    assert row["predicted_probability"] == 0.5
    assert row["prediction_correct"] is True


def _seed_rows(client, rows):
    """rows: [(aware kickoff, settled)] -> prediction ids in the order given."""
    from src.models import Match, Prediction

    ids = []
    with client.test_sessionmaker() as session:
        for n, (kickoff, settled) in enumerate(rows):
            match_id = str(uuid.uuid4())
            session.add(
                Match(
                    id=match_id, date=kickoff, home_team=f"H{n}", away_team=f"A{n}",
                    status="completed" if settled else "scheduled",
                    home_score=2 if settled else None,
                    away_score=1 if settled else None,
                    sport_key="soccer_epl",
                )
            )  # fmt: skip
            prediction = Prediction(
                match_id=match_id, kickoff=kickoff.replace(tzinfo=None),
                league="soccer_epl", home_prob=0.5, draw_prob=0.3, away_prob=0.2,
                actual_outcome="home" if settled else None,
                was_win=True if settled else None,
                profit=7.0 if settled else 0.0, result_settled=settled,
            )  # fmt: skip
            session.add(prediction)
            session.flush()
            ids.append(prediction.id)
        session.commit()
    return ids


def _history_ids(client, headers, query=""):
    resp = client.get(f"/history?{query}", headers=headers)
    assert resp.status_code == 200, resp.text
    return [row["id"] for row in resp.json()["items"]]


def test_history_is_ordered_by_kickoff_whatever_the_profit(client, auth_headers):
    older_but_richer = _seed_settled_prediction(
        client, kickoff_hours_ago=96, profit=500.0, tag="old"
    )
    newer_but_poorer = _seed_settled_prediction(
        client, kickoff_hours_ago=48, profit=1.0, tag="new"
    )

    ids = _history_ids(client, auth_headers("free"))

    assert ids == [newer_but_poorer, older_but_richer]  # newest kickoff first


@pytest.mark.parametrize("plan", ["free", "pro", "max"])
@pytest.mark.parametrize("sort_by", ["pnl", "result", "date", "anything"])
def test_history_rejects_sort_by_instead_of_silently_ignoring_it(
    client, auth_headers, plan, sort_by
):
    """Sorting by profit would reveal profit order even with the field hidden, so no
    sort_by is honoured — and a client that sends one must be told, not given
    date-ordered rows under a 200 it will take for a profit sort."""
    _seed_settled_prediction(client, kickoff_hours_ago=48, profit=1.0, tag="x")

    resp = client.get(
        f"/history?sort_by={sort_by}&sort_dir=desc", headers=auth_headers(plan)
    )

    assert resp.status_code == 422
    assert resp.json()["detail"]["error"] == "sort_by_not_supported"


def test_history_settled_only_false_adds_pending_rows_with_tier_redaction(
    client, auth_headers
):
    now = datetime.now(timezone.utc)
    settled, upcoming = _seed_rows(
        client, [(now - timedelta(hours=48), True), (now + timedelta(hours=3), False)]
    )
    free = auth_headers("free")

    assert _history_ids(client, free) == [settled]  # default: settled only
    everything = client.get("/history?settled_only=false", headers=free).json()["items"]
    assert [row["id"] for row in everything] == [upcoming, settled]  # kickoff desc

    pending = everything[0]  # free is live in its chosen league: no delay
    assert pending["probabilities"] is not None and pending["delayed"] is False
    assert pending["predicted_outcome"] == "H"
    assert pending["prediction_correct"] is None  # nothing has happened yet
    assert pending["result"] is None and pending["score"] is None

    pro_rows = client.get(
        "/history?settled_only=false", headers=auth_headers("pro")
    ).json()["items"]
    assert pro_rows[0]["predicted_outcome"] == "H"
    assert pro_rows[0]["result"] is None


@pytest.mark.parametrize("query", ["limit=0", "limit=501", "limit=-1", "offset=-1"])
def test_history_rejects_out_of_range_paging(client, auth_headers, query):
    assert (
        client.get(f"/history?{query}", headers=auth_headers("free")).status_code == 422
    )


def test_history_default_page_is_100_and_the_maximum_is_500(client, auth_headers):
    base = datetime.now(timezone.utc) - timedelta(hours=48)
    _seed_rows(client, [(base - timedelta(minutes=i), True) for i in range(101)])
    free = auth_headers("free")

    assert len(_history_ids(client, free)) == 100
    assert len(_history_ids(client, free, "limit=500")) == 101
    assert len(_history_ids(client, free, "limit=7")) == 7


def test_history_sort_dir_asc_reverses_the_kickoff_order(client, auth_headers):
    now = datetime.now(timezone.utc)
    ids = _seed_rows(  # seeded oldest first
        client, [(now - timedelta(hours=h), True) for h in (96, 72, 48)]
    )
    free = auth_headers("free")

    assert _history_ids(client, free, "sort_dir=asc") == ids
    assert _history_ids(client, free, "sort_dir=desc") == ids[::-1]
    assert _history_ids(client, free) == ids[::-1]  # desc is the default


@pytest.mark.parametrize("direction", ["desc", "asc"])
def test_history_pages_never_repeat_or_skip_rows_even_with_tied_kickoffs(
    client, auth_headers, direction
):
    """Three fixtures kick off at the same instant: without id as the final sort key,
    LIMIT/OFFSET pages may repeat or skip them."""
    now = datetime.now(timezone.utc)
    tied = now - timedelta(hours=60)
    ids = _seed_rows(
        client,
        [(now - timedelta(hours=90), True), (tied, True), (tied, True), (tied, True),
         (now - timedelta(hours=30), True)],
    )  # fmt: skip
    free = auth_headers("free")

    full = _history_ids(client, free, f"sort_dir={direction}&limit=500")
    pages = []
    for offset in (0, 2, 4):
        pages += _history_ids(
            client, free, f"sort_dir={direction}&limit=2&offset={offset}"
        )

    assert pages == full  # concatenated pages are exactly the full list
    assert sorted(full) == sorted(ids)  # nothing missing, nothing repeated
    tied_ids = ids[1:4]
    assert [i for i in full if i in tied_ids] == sorted(
        tied_ids, reverse=(direction == "desc")
    )  # ties broken by id, in the sort direction
    assert _history_ids(client, free, f"sort_dir={direction}&offset=50") == []


def test_free_today_feed_is_live_in_the_chosen_league(client, auth_headers):
    from src.models import Match, Prediction

    with client.test_sessionmaker() as session:
        kickoff = datetime.now(timezone.utc) + timedelta(hours=3)
        session.add(
            Match(
                id="m-up",
                date=kickoff,
                home_team="H",
                away_team="A",
                status="scheduled",
            )
        )
        session.add(
            Prediction(
                match_id="m-up",
                kickoff=kickoff.replace(tzinfo=None),
                league="soccer_epl",
                home_prob=0.5, draw_prob=0.3, away_prob=0.2,
            )
        )  # fmt: skip
        session.commit()

    body = client.get("/v1/predictions/today", headers=auth_headers("free")).json()

    assert len(body["items"]) == 1 and body["needs_league_choice"] is False
    assert body["items"][0]["probabilities"] == {"home": 0.5, "draw": 0.3, "away": 0.2}
    assert body["items"][0]["delayed"] is False
