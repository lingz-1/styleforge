"""PostgreSQL schema tests backed by ``information_schema``.

Each test gets its own isolated schema via the ``db_dsn`` fixture, so table
existence is asserted against ``current_schema()`` rather than ``sqlite_master``.
"""

from __future__ import annotations

import pytest

from styleforge.orchestration.task_router import TaskType
from styleforge.repositories.database import (
    SCHEMA_VERSION,
    connect,
    database_session,
    initialize_database,
)
from styleforge.repositories.task_run_repository import (
    fail_stale_task_runs,
    find_task_run_by_idempotency,
    finish_task_run,
    get_task_run,
    save_task_response,
    start_task_run,
)


@pytest.mark.parametrize(
    ("dsn", "env_timeout", "expected"),
    [
        ("postgresql://localhost/test", None, "10"),
        ("postgresql://localhost/test", "4", "4"),
        ("postgresql://localhost/test?connect_timeout=3", "4", "3"),
    ],
)
def test_database_connection_has_bounded_default_and_respects_configuration(
    monkeypatch, dsn: str, env_timeout: str | None, expected: str,
) -> None:
    from styleforge.repositories import database

    captured = {}

    def fake_connect(conninfo, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.delenv("PGCONNECT_TIMEOUT", raising=False)
    if env_timeout is not None:
        monkeypatch.setenv("PGCONNECT_TIMEOUT", env_timeout)
    monkeypatch.setattr(database.psycopg, "connect", fake_connect)
    connect(dsn)
    assert captured["connect_timeout"] == expected


def _table_names(dsn: str) -> set[str]:
    with connect(dsn) as connection:
        return {
            row["table_name"]
            for row in connection.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = current_schema()"
            )
        }


def _column_names(dsn: str, table: str) -> set[str]:
    with connect(dsn) as connection:
        return {
            row["column_name"]
            for row in connection.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = current_schema() AND table_name = %s",
                (table,),
            )
        }


def _schema_version(dsn: str) -> str:
    with connect(dsn) as connection:
        row = connection.execute(
            "SELECT value FROM schema_meta WHERE key = 'schema_version'"
        ).fetchone()
    assert row is not None
    return row["value"]


def test_initialize_rejects_a_database_from_a_newer_schema(db_dsn: str) -> None:
    with connect(db_dsn) as connection:
        connection.execute(
            "CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        connection.execute(
            "INSERT INTO schema_meta(key, value) VALUES('schema_version', %s)",
            (str(SCHEMA_VERSION + 1),),
        )
        connection.commit()

    with pytest.raises(RuntimeError, match="newer than this StyleForge build"):
        initialize_database(db_dsn)


def test_schema_contains_personal_wardrobe_import_tables(db_dsn: str) -> None:
    initialize_database(db_dsn)
    tables = _table_names(db_dsn)
    import_row_columns = _column_names(db_dsn, "wardrobe_import_rows")
    personal_item_columns = _column_names(db_dsn, "personal_wardrobe_items")

    assert _schema_version(db_dsn) == str(SCHEMA_VERSION)
    assert {
        "wardrobe_import_batches",
        "wardrobe_import_rows",
        "personal_wardrobe_items",
        "personal_item_embeddings",
        "task_runs",
    }.issubset(tables)
    assert {
        "external_order_id_hash",
        "order_status",
        "refund_status",
        "after_sale_status",
        "logistics_status",
        "order_eligibility",
    }.issubset(import_row_columns)
    assert {
        "external_order_id_hash",
        "order_submitted_at",
        "order_status",
        "shop_name",
    }.issubset(personal_item_columns)


def test_schema_v23_migrates_mixed_scopes_and_preserves_forgets(db_dsn: str) -> None:
    initialize_database(db_dsn)
    with database_session(db_dsn) as conn:
        conn.execute("""
            UPDATE schema_meta SET value = '23' WHERE key = 'schema_version';
            ALTER TABLE chat_sessions DROP COLUMN context_revision;
            ALTER TABLE catalog_items DROP COLUMN image_revision;
            ALTER TABLE preference_evidence DROP COLUMN origin_id;
            ALTER TABLE preference_evidence DROP COLUMN lifecycle_override;
            ALTER TABLE preference_model DROP COLUMN forgotten_at;
            DROP INDEX idx_preference_model_scoped_key;
            ALTER TABLE preference_model ADD UNIQUE (user_id, dimension, attribute, value);
            INSERT INTO preference_model
                (user_id, dimension, attribute, value, polarity, active, created_at, updated_at)
            SELECT member, 'garment', 'category', 'shirt', 'positive', enabled,
                   '2024-01-01T00:00:00+00:00', '2024-02-01T00:00:00+00:00'
            FROM (VALUES ('active', 1), ('forgotten', 0)) AS users(member, enabled);
            INSERT INTO preference_evidence
                (user_id, dimension, attribute, value, polarity, scope_json, source, created_at)
            SELECT user_id, dimension, attribute, value, sign, scene, 'behavior', created_at
            FROM preference_model CROSS JOIN (VALUES
                ('positive', '{"type": "global"}'),
                ('negative', '{"type":"contextual","seasons":["winter","winter"]}')
            ) AS evidence(sign, scene);
        """)
    initialize_database(db_dsn)
    initialize_database(db_dsn)
    with database_session(db_dsn) as conn:
        rows = conn.execute("""
            SELECT user_id, active, scope_json, support_count, contradiction_count, forgotten_at
            FROM preference_model ORDER BY user_id, support_count DESC
        """).fetchall()
        assert len(rows) == 4
        assert [(r["support_count"], r["contradiction_count"]) for r in rows[:2]] == [(1, 0), (0, 1)]
        assert rows[1]["scope_json"] == '{"seasons":["winter"],"type":"contextual"}'
        assert all(not r["active"] and r["forgotten_at"] for r in rows[2:])
    assert "image_revision" in _column_names(db_dsn, "catalog_items")
    assert "context_revision" in _column_names(db_dsn, "chat_sessions")


def test_schema_v24_contains_chat_memory_tasks_recognition_and_catalog_vision(
    db_dsn: str,
) -> None:
    initialize_database(db_dsn)
    with connect(db_dsn) as connection:
        tables = _table_names(db_dsn)
        indexes = {
            row["indexname"]
            for row in connection.execute(
                "SELECT indexname FROM pg_indexes WHERE schemaname = current_schema()"
            )
        }
        message_columns = _column_names(db_dsn, "chat_messages")
        event_columns = _column_names(db_dsn, "interaction_events")
        evidence_columns = _column_names(db_dsn, "preference_evidence")
        preference_columns = _column_names(db_dsn, "preference_model")
        catalog_columns = _column_names(db_dsn, "catalog_items")
        task_run_columns = _column_names(db_dsn, "task_runs")
        batch_columns = _column_names(db_dsn, "recognition_batches")
        batch_item_columns = _column_names(db_dsn, "recognition_batch_items")
        personal_embedding_columns = _column_names(
            db_dsn, "personal_item_embeddings"
        )

    assert SCHEMA_VERSION == 24
    assert "image_revision" in catalog_columns
    assert "context_revision" in _column_names(db_dsn, "chat_sessions")
    assert "origin_id" in evidence_columns
    assert "lifecycle_override" in evidence_columns
    assert "forgotten_at" in preference_columns
    assert "idx_preference_model_scoped_key" in indexes
    assert {"chat_sessions", "chat_messages"}.issubset(tables)
    # The retired user_memories table is gone, replaced by the evidence + model pair.
    assert "user_memories" not in tables
    assert {"interaction_events", "preference_evidence", "preference_model"}.issubset(
        tables
    )
    assert {"idx_chat_sessions_user_updated", "idx_chat_messages_session_created"}.issubset(
        indexes
    )
    assert {"result_json", "task_type", "run_id"}.issubset(message_columns)
    assert {"event_type", "context_json", "features_json"}.issubset(event_columns)
    assert {"polarity", "strength", "scope_json", "source"}.issubset(evidence_columns)
    assert {
        "dimension",
        "attribute",
        "value",
        "lifecycle",
        "support_count",
        "contradiction_count",
    }.issubset(preference_columns)
    # v12: catalog_items carries the raw dataset ID alongside UUID item_id.
    assert "dataset_item_id" in catalog_columns
    assert "diagnostics_json" in task_run_columns
    assert {"idx_catalog_dataset_item"}.issubset(indexes)
    assert {"recognition_batches", "recognition_batch_items"}.issubset(tables)
    assert "catalog_vision_analyses" in tables
    assert {
        "status",
        "total",
        "done",
        "succeeded",
        "failed",
        "embedding_json",
    }.issubset(batch_columns)
    assert {
        "item_index",
        "input_relative_path",
        "input_sha256",
        "attempt_count",
        "wardrobe_item_id",
    }.issubset(batch_item_columns)
    assert {
        "idx_recognition_batches_user_updated",
        "idx_recognition_batches_status",
        "idx_recognition_batch_items_status",
        "idx_catalog_vision_status",
    }.issubset(indexes)
    assert "input_fingerprint" in personal_embedding_columns
    assert {"srcc_observations", "srcc_observation_uses", "srcc_outfit_versions"}.issubset(
        tables
    )


def test_schema_v18_contains_durable_external_write_approval_tables(
    db_dsn: str,
) -> None:
    initialize_database(db_dsn)
    tables = _table_names(db_dsn)
    assert {"external_write_approvals", "external_write_approval_events"}.issubset(
        tables
    )
    assert {
        "approval_id",
        "subject",
        "run_id",
        "tool_name",
        "arguments_digest",
        "arguments_json",
        "status",
        "created_at",
        "expires_at",
        "approver",
        "decided_at",
        "consumed_at",
    }.issubset(_column_names(db_dsn, "external_write_approvals"))
    assert {
        "event_id",
        "subject",
        "denied_reference",
        "approval_id",
        "arguments_digest",
        "event_type",
        "status",
        "actor",
        "reason",
        "occurred_at",
    }.issubset(_column_names(db_dsn, "external_write_approval_events"))
    with connect(db_dsn) as connection:
        indexes = {
            row["indexname"]
            for row in connection.execute(
                "SELECT indexname FROM pg_indexes WHERE schemaname = current_schema()"
            )
        }
    assert {
        "idx_external_write_approvals_pending_scope",
        "idx_external_write_approvals_expiry",
        "idx_external_write_approval_events_approval",
        "idx_external_write_approval_events_run",
    }.issubset(indexes)


def test_v17_unbound_approvals_expire_once_without_retaining_arguments(db_dsn):
    initialize_database(db_dsn)
    with database_session(db_dsn) as connection:
        connection.execute("""
            ALTER TABLE external_write_approval_events
                DROP CONSTRAINT approval_event_binding, DROP COLUMN subject,
                DROP COLUMN denied_reference, ALTER COLUMN approval_id SET NOT NULL,
                ALTER COLUMN status SET NOT NULL;
            ALTER TABLE external_write_approvals DROP COLUMN subject;
            UPDATE schema_meta SET value = '17' WHERE key = 'schema_version';
            INSERT INTO external_write_approvals
                (approval_id, run_id, tool_name, arguments_digest, arguments_json,
                 status, created_at, expires_at)
            SELECT state, 'legacy-run', 'fixture', repeat('a', 64), '{}', state,
                   now(), now() + interval '1 hour'
            FROM unnest(ARRAY['pending', 'approved']) AS state;
        """)
    initialize_database(db_dsn)
    initialize_database(db_dsn)
    with database_session(db_dsn) as connection:
        assert connection.execute(
            "SELECT count(*) FROM external_write_approvals WHERE subject = 'legacy' "
            "AND status = 'expired' AND arguments_json IS NULL"
        ).fetchone()[0] == 2
        assert connection.execute(
            "SELECT count(*) FROM external_write_approval_events WHERE reason = 'unbound_legacy'"
        ).fetchone()[0] == 2


def test_v16_database_is_upgraded_without_losing_existing_rows(db_dsn: str) -> None:
    initialize_database(db_dsn)
    with connect(db_dsn) as connection:
        connection.execute(
            "DROP TABLE external_write_approval_events, external_write_approvals"
        )
        connection.execute(
            "UPDATE schema_meta SET value = '16' WHERE key = 'schema_version'"
        )
        connection.execute(
            """
            INSERT INTO user_preferences(user_id, preference_json, updated_at)
            VALUES ('existing-user', '{"style":"minimal"}', '2026-12-17T00:00:00Z')
            """
        )
        connection.commit()
    before = _table_names(db_dsn)
    assert "external_write_approvals" not in before

    initialize_database(db_dsn)

    after = _table_names(db_dsn)
    assert _schema_version(db_dsn) == str(SCHEMA_VERSION)
    assert {
        "external_write_approvals",
        "external_write_approval_events",
        "user_preferences",
    }.issubset(after)
    with connect(db_dsn) as connection:
        preserved = connection.execute(
            "SELECT preference_json FROM user_preferences WHERE user_id = 'existing-user'"
        ).fetchone()
    assert preserved is not None
    assert preserved["preference_json"] == '{"style":"minimal"}'


def test_task_run_round_trips_diagnostics(db_dsn: str) -> None:
    initialize_database(db_dsn)
    with database_session(db_dsn) as connection:
        run_id = start_task_run(
            connection,
            user_id="u",
            task_type=TaskType.OUTFIT_RECOMMEND,
            request="通勤穿什么",
        )
        finish_task_run(
            connection,
            run_id=run_id,
            status="completed",
            context_pack={},
            result={"status": "completed"},
            diagnostics={
                "wardrobe_retrieval": {"calls": 1, "modes": ["hybrid"]}
            },
        )
    with database_session(db_dsn) as connection:
        stored = get_task_run(connection, user_id="u", run_id=run_id)

    assert stored is not None
    assert stored["diagnostics"]["wardrobe_retrieval"] == {
        "calls": 1,
        "modes": ["hybrid"],
    }


def test_task_run_idempotency_response_round_trip(db_dsn: str) -> None:
    initialize_database(db_dsn)
    with database_session(db_dsn) as connection:
        run_id = start_task_run(
            connection,
            user_id="u",
            task_type=TaskType.STYLE_ADVICE,
            request="解释层次感",
            idempotency_key="request-1",
        )
        finish_task_run(
            connection,
            run_id=run_id,
            status="completed",
            context_pack={},
            result={"status": "completed"},
        )
        save_task_response(
            connection,
            run_id=run_id,
            response={"run_id": run_id, "status": "completed"},
        )
    with database_session(db_dsn) as connection:
        stored = find_task_run_by_idempotency(
            connection, user_id="u", idempotency_key="request-1"
        )
    assert stored is not None
    assert stored["response"] == {"run_id": run_id, "status": "completed"}


def test_stale_task_run_is_failed_on_recovery(db_dsn: str) -> None:
    initialize_database(db_dsn)
    with database_session(db_dsn) as connection:
        run_id = start_task_run(
            connection,
            user_id="u",
            task_type=TaskType.OUTFIT_RECOMMEND,
            request="推荐一套",
        )
        connection.execute(
            "UPDATE task_runs SET created_at = %s WHERE run_id = %s",
            ("2020-01-01T00:00:00+00:00", run_id),
        )
        assert fail_stale_task_runs(connection, older_than_seconds=1) == 1
        stored = get_task_run(connection, user_id="u", run_id=run_id)
    assert stored is not None
    assert stored["status"] == "failed"


def test_initialize_database_is_idempotent(db_dsn: str) -> None:
    initialize_database(db_dsn)
    initialize_database(db_dsn)
    assert _schema_version(db_dsn) == str(SCHEMA_VERSION)
    assert {"catalog_items", "chat_messages", "task_runs"}.issubset(_table_names(db_dsn))
    assert "diagnostics_json" in _column_names(db_dsn, "task_runs")
