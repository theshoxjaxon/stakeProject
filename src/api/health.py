"""Request counters for the owner's Health screen: refused requests, server errors and how
long answers take, per hour, in Redis. Nothing about who asked or what is kept.

Losing these numbers must never cost a request: every Redis error is swallowed.
"""

from __future__ import annotations

import time
from bisect import bisect_left
from collections import Counter as Tally
from datetime import datetime, timedelta, timezone

import redis as redis_lib
from starlette.concurrency import run_in_threadpool

from src.api.deps import get_redis

HOURS = 24
# Upper edges in ms. p95 is reported as the edge of its bucket, not an exact time.
EDGES = (10, 25, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 2000, 5000, 30000)
_COUNTED = {401, 402, 403, 429}


def _key(at: datetime) -> str:
    return f"health:{at:%Y%m%d%H}"


def bump(redis_client: redis_lib.Redis, *fields: str) -> None:
    try:
        key = _key(datetime.now(timezone.utc))
        with redis_client.pipeline() as pipe:
            for field in fields:
                pipe.hincrby(key, field, 1)
            pipe.expire(key, (HOURS + 2) * 3600)
            pipe.execute()
    except redis_lib.RedisError:
        pass


def read(redis_client: redis_lib.Redis) -> dict:
    now = datetime.now(timezone.utc)
    total: Tally = Tally()
    with redis_client.pipeline() as pipe:
        for h in range(HOURS):
            pipe.hgetall(_key(now - timedelta(hours=h)))
        for row in pipe.execute():
            total.update({k: int(v) for k, v in row.items()})
    requests = sum(total[f"ms{e}"] for e in EDGES)
    seen, p95 = 0, None
    for edge in EDGES:
        seen += total[f"ms{edge}"]
        if requests and seen >= 0.95 * requests:
            p95 = edge
            break
    return {
        "requests": requests,
        "p95_ms": p95,
        "bot_errors": total["bot_error"],
        "server_errors": total["5xx"],
        "refused": {str(code): total[str(code)] for code in sorted(_COUNTED)},
    }


class Counter:
    """ASGI middleware. `app_` is the FastAPI app, so tests' Redis override applies."""

    def __init__(self, app, app_):
        self.app, self.app_ = app, app_

    async def __call__(self, scope, receive, send):
        # the platform's own probes would drown real latency
        if scope["type"] != "http" or scope["path"] in ("/healthz", "/readyz"):
            return await self.app(scope, receive, send)
        started, status = time.perf_counter(), 500

        async def watch(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, watch)
        finally:
            ms = (time.perf_counter() - started) * 1000
            fields = [f"ms{EDGES[min(bisect_left(EDGES, ms), len(EDGES) - 1)]}"]
            if status in _COUNTED:
                fields.append(str(status))
            if status >= 500:
                fields.append("5xx")
                if scope["path"] == "/v1/telegram/webhook":
                    fields.append("bot_error")
            redis_client = self.app_.dependency_overrides.get(get_redis, get_redis)()
            await run_in_threadpool(bump, redis_client, *fields)
