"""Test adapter: serialize a prediction as a caller on a named plan.

serialize_prediction takes (prediction, entitlements, user_context). Tests mostly think
in plans ("what does a pro caller see?"), so this resolves the plan's entitlements and,
for a free caller, whether the row is in the free sample (default: yes, when its league
is the one the test rows use).
"""

from __future__ import annotations

from src.api.serializers import serialize_prediction as _serialize
from src.billing.access import UserContext
from src.billing.entitlements import entitlements_for


def serialize_prediction(
    prediction, plan: str = "free", *, free_league: str | None = "soccer_epl", **kwargs
) -> dict:
    return _serialize(
        prediction,
        entitlements_for(plan),
        UserContext(
            free_league,
            frozenset(
                {prediction.match_id} if prediction.league == free_league else ()
            ),
        ),
        **kwargs,
    )
