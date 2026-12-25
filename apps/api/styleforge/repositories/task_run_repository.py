"""Persistence for all v3.3 task executions."""

from __future__ import annotations

import json
from styleforge.repositories.database import Connection
import uuid
from datetime import datetime, timezone
from typing import Any

from styleforge.orchestration.task_router import TaskType


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def start_task_run(
    connection: Connection,
    *,
    user_id: str,
    task_type: TaskType,
    request: str,
    idempotency_key: str = "",
    request_fingerprint: str = "",
) -> str:
    run_id = str(uuid.uuid4())
    connection.execute(
        """
        INSERT INTO task_runs(
            run_id, user_id, task_type, request, idempotency_key, request_fingerprint, status, created_at
        )
        VALUES (%s, %s, %s, %s, %s, %s, 'running', %s)
        """,
        (run_id, user_id, task_type.value, request, idempotency_key, request_fingerprint, _now()),
    )
    from styleforge.repositories.task_recovery import attach
    attach(connection,run_id)
    return run_id


def finish_task_run(
    connection: Connection,
    *,
    run_id: str,
    status: str,
    context_pack: dict[str, Any],
    result: dict[str, Any],
    diagnostics: dict[str, Any] | None = None,
) -> None:
    connection.execute(
        """
        UPDATE task_runs
        SET status = %s, context_pack_json = %s, result_json = %s,
            diagnostics_json = %s, finished_at = %s
        WHERE run_id = %s
        """,
        (
            status,
            json.dumps(context_pack, ensure_ascii=False, sort_keys=True),
            json.dumps(result, ensure_ascii=False, sort_keys=True),
            json.dumps(diagnostics or {}, ensure_ascii=False, sort_keys=True),
            _now(),
            run_id,
        ),
    )


def fail_task_run(
    connection: Connection,
    *,
    run_id: str,
    error: BaseException,
    context_pack: dict[str, Any] | None = None,
) -> None:
    connection.execute(
        """
        UPDATE task_runs
        SET status = 'failed', context_pack_json = COALESCE(%s, context_pack_json),
            error_message = %s, finished_at = %s, diagnostics_json = %s
        WHERE run_id = %s
        """,
        (
            json.dumps(context_pack, ensure_ascii=False, sort_keys=True) if context_pack is not None else None,
            str(error)[:2000],
            _now(),
            json.dumps({"llm": getattr(error, "llm_usage", {}) or {},
                        "route": getattr(error, "task_route", {}) or {}}, ensure_ascii=False, sort_keys=True),
            run_id,
        ),
    )


def get_task_run(
    connection: Connection,
    *,
    user_id: str,
    run_id: str,
) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT * FROM task_runs WHERE run_id = %s AND user_id = %s",
        (run_id, user_id),
    ).fetchone()
    if row is None:
        return None
    return {
        "run_id": row["run_id"],
        "user_id": row["user_id"],
        "task_type": row["task_type"],
        "request": row["request"],
        "idempotency_key": row["idempotency_key"],
        "status": row["status"],
        "context_pack": json.loads(row["context_pack_json"]),
        "result": json.loads(row["result_json"]) if row["result_json"] else None,
        "response": json.loads(row["response_json"]) if row["response_json"] else None,
        "diagnostics": json.loads(row["diagnostics_json"] or "{}"),
        "error_message": row["error_message"],
        "created_at": row["created_at"],
        "finished_at": row["finished_at"],
    }


def find_task_run_by_idempotency(
    connection: Connection,
    *,
    user_id: str,
    idempotency_key: str,
) -> dict[str, Any] | None:
    if not idempotency_key:
        return None
    row = connection.execute(
        "SELECT run_id, fingerprint AS request_fingerprint FROM task_recovery "
        "WHERE user_id=%s AND root_key=%s AND state='resolved'",
        (user_id, idempotency_key),
    ).fetchone() or connection.execute(
        "SELECT run_id, request_fingerprint FROM task_runs WHERE user_id = %s AND idempotency_key = %s",
        (user_id, idempotency_key),
    ).fetchone()
    if row is None:
        return None
    stored = get_task_run(connection, user_id=user_id, run_id=row["run_id"])
    if stored is not None:
        stored["request_fingerprint"] = row["request_fingerprint"]
    return stored


def save_task_response(
    connection: Connection,
    *,
    run_id: str,
    response: dict[str, Any],
) -> None:
    connection.execute(
        "UPDATE task_runs SET response_json = %s WHERE run_id = %s",
        (json.dumps(response, ensure_ascii=False, sort_keys=True), run_id),
    )


def fail_stale_task_runs(
    connection: Connection,
    *,
    older_than_seconds: int = 900,
) -> int:
    """Close runs abandoned by process termination before accepting traffic."""
    cursor = connection.execute(
        """
        UPDATE task_runs
        SET status = 'failed',
            error_message = 'task interrupted before completion',
            finished_at = %s
        WHERE status = 'running'
          AND created_at::timestamptz < NOW() - (%s * INTERVAL '1 second')
        """,
        (_now(), max(1, int(older_than_seconds))),
    )
    return cursor.rowcount
