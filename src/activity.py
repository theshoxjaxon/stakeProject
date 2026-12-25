"""Who used the apps, per day (the owner's dashboard). One small upsert per event."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from sqlalchemy import update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.models import Activity

LOCAL = timezone(timedelta(hours=5))  # Tashkent, no daylight saving


def local_day(at: datetime | None = None) -> date:
    return (at or datetime.now(timezone.utc)).astimezone(LOCAL).date()


def record(db: Session, source: str, kind: str, who: str) -> None:
    """Commits. Two first events at once: the loser of the insert adds to the winner's row."""
    key = {"day": local_day(), "source": source, "kind": kind, "who": who}
    add = update(Activity).filter_by(**key).values(n=Activity.n + 1)
    if not db.execute(add).rowcount:
        try:
            with db.begin_nested():
                db.add(Activity(**key, n=1))
        except IntegrityError:
            db.execute(add)
    db.commit()
