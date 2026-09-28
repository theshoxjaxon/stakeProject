"""Layer 2: tier contract — what each plan must NOT see, at the HTTP layer.

test_serializers.py proves the serializer's logic; these prove no route hands
a caller more than the serializer allows, and that nothing leaks through a
side door (raw column names, sort order).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest

PRO_ONLY = {
    "fair_probabilities",
    "edge_percent",
    "recommended_selection",
    "kelly_stake_percent",
}
PREMIUM_ONLY = {"model_version", "feature_breakdown", "settlement"}
# Fields inside `settlement` — premium-only wherever they appear.
SETTLEMENT_KEYS = {
    "result_settled",
    "actual_outcome",
    "was_win",
    "profit",
    "settled_at",
}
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
    assert len(history.json()) == 1
    return {"/v1/predictions/{id}": by_id.json(), "/history": history.json()}


@pytest.mark.parametrize("route", ["/v1/predictions/{id}", "/history"])
def test_free_sees_neither_pro_nor_premium_fields(client, auth_headers, route):
    keys = _keys(_bodies(client, auth_headers, "free")[route])

    assert not keys & PRO_ONLY
    assert not keys & PREMIUM_ONLY
    assert not keys & SETTLEMENT_KEYS
    assert not keys & NEVER_EXPOSED


@pytest.mark.parametrize("route", ["/v1/predictions/{id}", "/history"])
def test_pro_has_pro_fields_but_no_premium_fields(client, auth_headers, route):
    keys = _keys(_bodies(client, auth_headers, "pro")[route])

    assert PRO_ONLY <= keys
    assert not keys & PREMIUM_ONLY
    assert not keys & SETTLEMENT_KEYS
    assert not keys & NEVER_EXPOSED


@pytest.mark.parametrize("route", ["/v1/predictions/{id}", "/history"])
def test_premium_has_everything_but_still_no_raw_columns(client, auth_headers, route):
    keys = _keys(_bodies(client, auth_headers, "premium")[route])

    assert PRO_ONLY | PREMIUM_ONLY | SETTLEMENT_KEYS <= keys
    assert not keys & NEVER_EXPOSED


def test_free_history_never_reveals_outcomes_or_profit(client, auth_headers):
    """A settled, winning, profitable prediction — free still learns none of that."""
    _seed_settled_prediction(client, kickoff_hours_ago=48, profit=12345.0, tag="B")

    body = client.get("/history", headers=auth_headers("free")).text

    assert "12345" not in body
    assert "was_win" not in body


def test_history_sort_param_cannot_leak_hidden_profit_ordering(client, auth_headers):
    """Sorting by profit would reveal profit order even with the field hidden."""
    older_but_richer = _seed_settled_prediction(
        client, kickoff_hours_ago=96, profit=500.0, tag="old"
    )
    newer_but_poorer = _seed_settled_prediction(
        client, kickoff_hours_ago=48, profit=1.0, tag="new"
    )
    headers = auth_headers("free")

    default = [p["id"] for p in client.get("/history", headers=headers).json()]
    by_pnl = [
        p["id"]
        for p in client.get(
            "/history?sort_by=pnl&sort_dir=desc", headers=headers
        ).json()
    ]

    assert default == [newer_but_poorer, older_but_richer]  # newest kickoff first
    assert by_pnl == default  # sort_by is not honored


def test_free_today_feed_withholds_probabilities_for_upcoming_fixtures(
    client, auth_headers
):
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

    rows = client.get("/v1/predictions/today", headers=auth_headers("free")).json()

    assert len(rows) == 1
    assert rows[0]["probabilities"] is None
    assert rows[0]["delayed"] is True
