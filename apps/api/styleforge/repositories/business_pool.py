"""Bounded PostgreSQL pools owned by API lifespans, never by migrations."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import logging
import os
from threading import Lock
from time import perf_counter
from typing import Any

from psycopg.conninfo import conninfo_to_dict

_lock = Lock()
_logger = logging.getLogger(__name__)


@dataclass
class _Entry:
    pool: Any
    owners: int = 1
    leased: int = 0
    peak: int = 0
    usage: float = 0.0


_entries: dict[str, _Entry] = {}


def _setting(name: str, default: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, ""))
    except ValueError:
        return default
    return value if 1 <= value <= maximum else default


def _configure(raw):
    from styleforge.repositories.database import PgConnection, _configure_business_timeouts

    _configure_business_timeouts(PgConnection(raw))
    raw.commit()


def _reset(raw):
    # A subsequent request must never inherit role, session variables, locks,
    # LISTEN targets, temp objects or a prior caller's server-side statements.
    raw.autocommit = True
    try:
        raw.execute("DISCARD ALL")
    finally:
        raw.autocommit = False
    _configure(raw)


def _open(dsn):
    from psycopg_pool import ConnectionPool
    from styleforge.repositories.database import sqlite_like_row_factory

    connect_timeout = conninfo_to_dict(dsn).get("connect_timeout") or os.getenv("PGCONNECT_TIMEOUT") or "10"
    size = _setting("STYLEFORGE_DB_POOL_SIZE", 12, 128)
    pool = ConnectionPool(
        dsn, min_size=0, max_size=size, open=False,
        kwargs={"row_factory": sqlite_like_row_factory, "connect_timeout": connect_timeout,
                "prepare_threshold": None},
        timeout=_setting("STYLEFORGE_DB_POOL_TIMEOUT_MS", 3000, 60000) / 1000,
        max_waiting=_setting("STYLEFORGE_DB_POOL_MAX_WAITING", 48, 1024),
        max_idle=120, num_workers=min(3, size),
        configure=_configure, reset=_reset, check=ConnectionPool.check_connection,
    )
    pool.open()
    return pool


def active_pool(dsn):
    with _lock:
        entry = _entries.get(dsn)
        return entry.pool if entry else None


def reserve_pool(dsn):
    """Pin before getconn: the HTTP lifespan may end during background checkout."""
    with _lock:
        entry = _entries.get(dsn)
        if entry:
            entry.owners += 1
        return entry


def release_pool(dsn, entry):
    with _lock:
        entry.owners -= 1
        close = entry.owners == 0
        if close:
            del _entries[dsn]
    if close:
        entry.pool.close(timeout=5)


def record_lease(dsn, pool, acquired_at=None):
    now = perf_counter()
    with _lock:
        entry = _entries.get(dsn)
        if entry and entry.pool is pool:
            if acquired_at is None:
                entry.leased += 1
                entry.peak = max(entry.peak, entry.leased)
            else:
                entry.leased -= 1
                entry.usage += (now - acquired_at) * 1000
    return now


@contextmanager
def database_pool(dsn: str):
    """Explicit lifecycle keeps scripts and separate schemas isolated."""
    if os.getenv("STYLEFORGE_DB_POOL_ENABLED", "true").strip().lower() in {"0", "false", "off"}:
        yield None
        return
    with _lock:
        entry = _entries.get(dsn)
        if entry:
            entry.owners += 1
        else:
            try:
                entry = _Entry(_open(dsn))
            except ImportError:
                _logger.warning("database_pool_dependency_unavailable")
            else:
                _entries[dsn] = entry
    if not entry:
        yield None
        return
    try:
        yield entry.pool
    finally:
        release_pool(dsn, entry)


_COUNTERS = (
    "requests_num", "requests_queued", "requests_wait_ms", "requests_errors",
    "connections_num", "connections_ms", "connections_errors", "connections_lost",
    "returns_bad", "usage_ms",
)
_GAUGES = ("pool_size", "pool_available", "pool_max", "requests_waiting", "leased", "peak_leased")


def pool_snapshot(dsn: str) -> dict[str, int]:
    pool = active_pool(dsn)
    stats = pool.get_stats() if pool else {}
    with _lock:
        entry = _entries.get(dsn)
        if entry and entry.pool is pool:
            stats.update(leased=entry.leased, peak_leased=entry.peak, usage_ms=int(entry.usage))
    return {"enabled": int(pool is not None), **{
        name: int(stats.get(name, 0)) for name in (*_GAUGES, *_COUNTERS)
    }}


def pool_metrics(dsn: str) -> str:
    lines = []
    for key, value in pool_snapshot(dsn).items():
        name = "styleforge_db_pool_" + key.removeprefix("pool_")
        kind = "counter" if key in _COUNTERS else "gauge"
        if kind == "counter":
            name += "_total"
        lines.extend((f"# TYPE {name} {kind}", f"{name} {value}"))
    return "\n".join(lines) + "\n"
