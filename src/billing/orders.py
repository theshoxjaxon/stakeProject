"""Order creation. No checkout or provider call lives here yet (webhooks come later)."""

from __future__ import annotations

import uuid

from sqlalchemy.orm import Session

from src.models import Order, PlanPrice


def create_order(
    session: Session,
    *,
    org_id: uuid.UUID,
    user_id: uuid.UUID | None,
    plan_price_id: int,
    provider: str,
) -> Order:
    """A pending order for one catalog price. The amount and currency are COPIED from the
    price now, so a later catalog change never alters what this order cost."""
    price = session.get(PlanPrice, plan_price_id)
    if price is None or not price.active:
        raise ValueError(f"no active plan price {plan_price_id}")
    order = Order(
        org_id=org_id,
        user_id=user_id,
        plan_price_id=price.id,
        amount_minor=int(price.amount_minor),
        currency=price.currency,
        provider=provider,
        status="pending",
    )
    session.add(order)
    session.flush()
    return order
