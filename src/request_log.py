"""One JSON log line per API request (turn off the platform's request logs too: the URL holds user
text). Carries the route template and timings only: never an id, a query or a header."""

import contextvars
import json
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from sqlalchemy import event


@dataclass
class RequestStats:
    db_ms: float = 0.0
    db_calls: int = 0
    embed_ms: float = 0.0
    embed_calls: int = 0


_stats: contextvars.ContextVar[RequestStats | None] = contextvars.ContextVar(
    "request_stats", default=None
)


def start() -> tuple[RequestStats, contextvars.Token[RequestStats | None]]:
    stats = RequestStats()
    return stats, _stats.set(stats)


def finish(token: contextvars.Token[RequestStats | None]) -> None:
    _stats.reset(token)


@asynccontextmanager
async def timed_embed() -> AsyncIterator[None]:
    stats = _stats.get()
    start_time = time.perf_counter()
    try:
        yield
    finally:
        if stats is not None:
            stats.embed_calls += 1
            stats.embed_ms += (time.perf_counter() - start_time) * 1000


def _before(conn: Any, *_: Any) -> None:
    conn.info["_reqlog_t0"] = time.perf_counter()


def _after(conn: Any, *_: Any) -> None:
    stats = _stats.get()
    t0 = conn.info.pop("_reqlog_t0", None)
    if stats is not None and t0 is not None:
        stats.db_calls += 1
        stats.db_ms += (time.perf_counter() - t0) * 1000


def register_db_timing(sync_engine: Any) -> None:
    event.listen(sync_engine, "before_cursor_execute", _before)
    event.listen(sync_engine, "after_cursor_execute", _after)


def log_request(
    stats: RequestStats, *, route: str, method: str, status: int, total_s: float
) -> None:
    # `ms` is the time until the response starts: for a streaming response it is the time
    # to first byte, and DB or embed work done while streaming is not counted.
    # `embed_ms` sums the calls, so overlapping calls add up to more than their wall time.
    # One bare JSON object on stdout: Cloud Run parses it as jsonPayload, and
    # `severity` becomes the entry's severity.
    print(
        json.dumps(
            {
                "severity": "INFO",
                "message": f"request {method} {route} {status}",
                "event": "request",
                "route": route,
                "method": method,
                "status": status,
                "ms": round(total_s * 1000, 1),
                "db_ms": round(stats.db_ms, 1),
                "db_calls": stats.db_calls,
                "embed_ms": round(stats.embed_ms, 1),
                "embed_calls": stats.embed_calls,
            }
        ),
        file=sys.stdout,
        flush=True,
    )
