"""Real PostgreSQL timeouts and connection loss in an isolated test schema."""

import psycopg
from psycopg.conninfo import conninfo_to_dict, make_conninfo
import pytest

from styleforge.repositories.database import (
    _configure_business_timeouts,
    connect,
    database_session,
    initialize_database,
)


def _verify_recovery(dsn: str) -> None:
    with database_session(dsn) as conn:
        assert not conn.execute("SELECT 1 FROM schema_meta WHERE key = 'pending'").fetchone()
        conn.execute("INSERT INTO schema_meta VALUES ('recovered', 'yes')")
    with database_session(dsn) as conn:
        row = conn.execute("SELECT value FROM schema_meta WHERE key = 'recovered'").fetchone()
        assert row["value"] == "yes"


def test_lock_timeout_rolls_back_and_reconnects(db_dsn, monkeypatch):
    monkeypatch.setenv("STYLEFORGE_DB_LOCK_TIMEOUT_MS", "80")
    initialize_database(db_dsn)
    with connect(db_dsn) as owner:
        owner.execute("SELECT 1 FROM schema_meta WHERE key = 'schema_version' FOR UPDATE")
        with pytest.raises(psycopg.errors.LockNotAvailable):
            with database_session(db_dsn) as blocked:
                # A watchdog also bounds this test if lock_timeout regresses.
                blocked.execute("SET LOCAL statement_timeout = '2s'")
                blocked.execute("INSERT INTO schema_meta VALUES ('pending', 'one')")
                blocked.execute("SELECT 1 FROM schema_meta WHERE key = 'schema_version' FOR UPDATE")
        assert blocked.closed
    _verify_recovery(db_dsn)


def test_statement_timeout_rolls_back_and_reconnects(db_dsn, monkeypatch):
    monkeypatch.setenv("STYLEFORGE_DB_STATEMENT_TIMEOUT_MS", "80")
    initialize_database(db_dsn)
    with pytest.raises(psycopg.errors.QueryCanceled):
        with database_session(db_dsn) as conn:
            conn.execute("INSERT INTO schema_meta VALUES ('pending', 'one')")
            conn.execute("SELECT pg_sleep(1)")
    assert conn.closed
    _verify_recovery(db_dsn)


def test_lost_connection_at_commit_preserves_original_error(db_dsn, monkeypatch):
    initialize_database(db_dsn)
    attempts = []
    errors = []
    with pytest.raises(psycopg.Error) as failed:
        with database_session(db_dsn) as conn:
            conn.execute("INSERT INTO schema_meta VALUES ('pending', 'one')")
            original_commit = conn.commit
            original_rollback = conn.rollback

            def disconnect_at_commit():
                attempts.append("commit")
                conn.close()
                try:
                    original_commit()
                except psycopg.Error as exc:
                    errors.append(exc)
                    raise

            def record_rollback():
                attempts.append("rollback")
                original_rollback()

            monkeypatch.setattr(conn, "commit", disconnect_at_commit)
            monkeypatch.setattr(conn, "rollback", record_rollback)
    assert failed.value is errors[0]
    assert attempts == ["commit", "rollback"] and conn.closed
    _verify_recovery(db_dsn)


@pytest.mark.parametrize("via_environment", [False, True])
def test_explicit_client_timeouts_take_precedence(db_dsn, monkeypatch, via_environment):
    monkeypatch.setenv("STYLEFORGE_DB_LOCK_TIMEOUT_MS", "50")
    monkeypatch.setenv("STYLEFORGE_DB_STATEMENT_TIMEOUT_MS", "50")
    params = conninfo_to_dict(db_dsn)
    options = params.pop("options") + " -c lock_timeout=850 -c statement_timeout=1200"
    if via_environment:
        monkeypatch.setenv("PGOPTIONS", options)
    else:
        params["options"] = options
    with database_session(make_conninfo(**params)) as conn:
        values = conn.execute("""
            SELECT name, setting FROM pg_settings WHERE name IN ('lock_timeout', 'statement_timeout')
        """).fetchall()
        assert {r["name"]: r["setting"] for r in values} == {
            "lock_timeout": "850", "statement_timeout": "1200",
        }


def test_existing_stricter_limits_survive_business_configuration(db_dsn, monkeypatch):
    monkeypatch.setenv("STYLEFORGE_DB_LOCK_TIMEOUT_MS", "5000")
    monkeypatch.setenv("STYLEFORGE_DB_STATEMENT_TIMEOUT_MS", "30000")
    with connect(db_dsn) as conn:
        conn.execute("SET lock_timeout = '250ms'; SET statement_timeout = '550ms'")
        _configure_business_timeouts(conn)
        assert conn.execute("SHOW lock_timeout").fetchone()[0] == "250ms"
        assert conn.execute("SHOW statement_timeout").fetchone()[0] == "550ms"


def test_bad_timeout_configuration_uses_bounded_defaults(db_dsn, monkeypatch):
    monkeypatch.setenv("STYLEFORGE_DB_LOCK_TIMEOUT_MS", "-5")
    monkeypatch.setenv("STYLEFORGE_DB_STATEMENT_TIMEOUT_MS", "unbounded")
    with database_session(db_dsn) as conn:
        values = conn.execute("""
            SELECT name, setting FROM pg_settings WHERE name IN ('lock_timeout', 'statement_timeout')
        """).fetchall()
        effective = {r["name"]: int(r["setting"]) for r in values}
        assert 0 < effective["lock_timeout"] <= 5000
        assert 0 < effective["statement_timeout"] <= 30000
