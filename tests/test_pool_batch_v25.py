from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from time import monotonic, sleep

import psycopg
import pytest

from styleforge.repositories.business_pool import (
    active_pool, database_pool, pool_metrics, pool_snapshot,
)
from styleforge.repositories.database import database_session
from styleforge.services.query_batch import QueryBatch


def test_pool_reuses_but_clears_session_state_and_releases_resources(db_dsn, monkeypatch):
    monkeypatch.setenv("STYLEFORGE_DB_POOL_SIZE", "1")
    with database_pool(db_dsn) as pool:
        with database_pool(db_dsn) as nested:
            assert pool and pool is nested
            with database_session(db_dsn) as c:
                assert pool_snapshot(db_dsn)["leased"] == 1
                pid = c.execute("SELECT pg_backend_pid()").fetchone()[0]
                c.execute("CREATE TEMP TABLE private_turn (id int)")
                c.execute("SET application_name = 'private_turn'")
        with database_session(db_dsn) as c:
            assert c.execute("SELECT pg_backend_pid()").fetchone()[0] == pid
            assert c.execute("SELECT to_regclass('pg_temp.private_turn')").fetchone()[0] is None
            assert c.execute("SHOW application_name").fetchone()[0] != "private_turn"
            assert c.execute("SHOW statement_timeout").fetchone()[0] != "0"
        with pytest.raises(psycopg.errors.DivisionByZero):
            with database_session(db_dsn) as c:
                c.execute("SELECT 1/0")
        with database_session(db_dsn) as c:
            assert c.execute("SELECT 1 AS ok").fetchone()["ok"] == 1
        stats = pool_snapshot(db_dsn)
        assert stats["leased"] == 0 and stats["peak_leased"] == 1 and stats["usage_ms"] > 0
        assert stats["connections_num"] == 1 and stats["requests_num"] >= 4
        metrics = pool_metrics(db_dsn)
        assert "styleforge_db_pool_enabled 1" in metrics and db_dsn not in metrics
    assert not active_pool(db_dsn) and pool.closed


def test_pool_saturation_and_disconnect_recover_without_bypass(db_dsn, monkeypatch):
    monkeypatch.setenv("STYLEFORGE_DB_POOL_SIZE", "1")
    monkeypatch.setenv("STYLEFORGE_DB_POOL_TIMEOUT_MS", "350")
    with database_pool(db_dsn):
        with database_session(db_dsn):
            with pytest.raises(psycopg.OperationalError):
                with database_session(db_dsn):
                    pytest.fail("Must not create an unbounded fallback connection")
        assert pool_snapshot(db_dsn)["requests_errors"] >= 1
        with pytest.raises(psycopg.OperationalError):
            with database_session(db_dsn) as c:
                c.close()
        with database_session(db_dsn) as c:
            assert c.execute("SELECT 1").fetchone()[0] == 1
        assert pool_snapshot(db_dsn)["connections_num"] >= 2


def test_pool_disable_uses_direct_session(db_dsn, monkeypatch):
    monkeypatch.setenv("STYLEFORGE_DB_POOL_ENABLED", "false")
    with database_pool(db_dsn) as pool:
        assert pool is None
        with database_session(db_dsn) as c:
            assert c.execute("SELECT 42").fetchone()[0] == 42
        assert c.closed


def test_in_flight_checkout_outlives_app_shutdown(db_dsn, monkeypatch):
    queued, allow_acquire = Event(), Event()

    def work():
        with database_session(db_dsn) as c:
            return c.execute("SELECT 1").fetchone()[0]

    with ThreadPoolExecutor(1) as workers:
        with database_pool(db_dsn) as pool:
            original = pool.getconn

            def slow_checkout():
                queued.set()
                assert allow_acquire.wait(timeout=5)
                return original()

            monkeypatch.setattr(pool, "getconn", slow_checkout)
            future = workers.submit(work)
            assert queued.wait(timeout=5)
        assert not pool.closed
        allow_acquire.set()
        assert future.result(timeout=10) == 1
        assert pool.closed and active_pool(db_dsn) is None


@pytest.mark.parametrize("fail_one", [False, True])
def test_query_batch_preserves_order_and_isolates_failed_rows(fail_one):
    batch = QueryBatch(4)
    lock, start, release = Lock(), Event(), Event()
    sizes = []

    def encode(texts):
        sizes.append(len(texts))
        if texts == ["first"]:
            start.set()
            assert release.wait(timeout=5)
        if fail_one and "bad" in texts:
            raise ValueError("Invalid text")
        return [s.upper() for s in texts]

    with ThreadPoolExecutor(5) as executor:
        first = executor.submit(batch.encode, "first", encode, lock)
        assert start.wait(timeout=5)
        rest = {q: executor.submit(batch.encode, q, encode, lock) for q in ("a", "bad", "c", "d")}
        until = monotonic() + 4
        while len(batch._pending) < 4 and monotonic() < until:
            sleep(0.005)
        release.set()
        assert first.result(timeout=5)[0] == "FIRST"
        for query, future in rest.items():
            if fail_one and query == "bad":
                with pytest.raises(ValueError):
                    future.result(timeout=5)
            else:
                vector, stats = future.result(timeout=5)
                assert vector == query.upper() and stats["batch_size"] == 4
    assert sizes[:2] == [1, 4]
    assert batch.encode("fresh", encode, lock)[0] == "FRESH"


def test_category_projection_matches_original_scope_and_does_not_cross_users(db_dsn):
    from styleforge.repositories.catalog_repository import upsert_items
    from styleforge.repositories.database import initialize_database
    from styleforge.repositories.wardrobe_repository import add_items, list_items
    from styleforge.services.item_lookup import lookup_types, norm
    from styleforge.orchestration.item_lookup import Lookup
    from tests.helpers import make_item

    initialize_database(db_dsn)
    with database_session(db_dsn) as c:
        upsert_items(c, [
            make_item(key, kind, key, "black")
            for key, kind in [("a", "shirt"), ("b", "top"), ("c", "pants"), ("d", "shirt")]
        ], "scope-test")
        add_items(c, "u", ["a", "b", "c"])
        add_items(c, "v", ["d"])
        types = lookup_types(Lookup(category="top", facets=[]))
        scoped = list_items(c, "u", item_types=types)
        assert [i.item_id for i in scoped] == ["a", "b"]
        assert scoped == [i for i in list_items(c, "u") if norm(i.item_type) in types]


def test_batch_distinct_prompt_counts_preserve_alignment():
    batch, lock = QueryBatch(2), Lock()
    result, timing = batch.encode_group(
        ["first", "second", "third"], lambda group: list(map(str.upper, group)), lock
    )
    assert result == ["FIRST", "SECOND", "THIRD"] and timing["batch_size"] == 1
