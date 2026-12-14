"""The price catalog. Money is an int in the currency's minor unit, never a float."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.models import PlanPrice


def active_prices(session: Session) -> list[PlanPrice]:
    return list(
        session.execute(
            select(PlanPrice)
            .where(PlanPrice.active.is_(True))
            .order_by(PlanPrice.plan, PlanPrice.days, PlanPrice.currency)
        ).scalars()
    )


def active_price(
    session: Session, plan: str, period: str, currency: str = "UZS"
) -> PlanPrice | None:
    return session.execute(
        select(PlanPrice).where(
            PlanPrice.plan == plan,
            PlanPrice.period == period,
            PlanPrice.currency == currency,
            PlanPrice.active.is_(True),
        )
    ).scalar_one_or_none()


def format_amount(amount_minor: int, currency: str) -> str:
    """'67 000 UZS' (tiyin shown only when non-zero: '67 000.50 UZS'); '100 XTR'."""
    if currency == "UZS":
        whole, tiyin = divmod(amount_minor, 100)
        text = f"{whole:,}".replace(",", " ")
        return f"{text}.{tiyin:02d} UZS" if tiyin else f"{text} UZS"
    return f"{amount_minor:,} {currency}".replace(",", " ")
