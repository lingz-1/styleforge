"""PostgreSQL-backed external-write approval gate.

Each public operation uses a short database transaction. Approval decisions and
the single-use consumption are serialized by row locks, so separate processes
and workers observe one authoritative state. Pending/approved arguments remain
available for the trusted host to review; terminal states clear the raw
arguments and retain only the digest in the audit trail.

This gate still only authorizes a connector's handler. It does not register a
model tool, expose a confirmation HTTP endpoint, or implement an external
write connector.
"""

from __future__ import annotations

import json
import logging
import secrets
from typing import Any, Callable, Mapping, TypeVar

from styleforge.agentic.runtime.external_write_approval import (
    ExternalWriteApproval,
    ExternalWriteApprovalError,
    approval_subject,
    audit_actor,
    audit_approval_denial,
    denial_reference,
    canonical_write_arguments,
    write_arguments_digest,
)
from styleforge.repositories.database import database_session
from styleforge.security.principal import current


logger = logging.getLogger(__name__)
T = TypeVar("T")
_APPROVALS = "external_write_approvals"
_EVENTS = "external_write_approval_events"


class PostgresExternalWriteApprovalGate:
    """Durable approval state shared by API/test workers via PostgreSQL.

    ``TOOL_NOT_AUTHORIZED`` remains the runtime error for storage failures. A
    failed transaction is rolled back and the connector handler never runs; no
    in-memory fallback is attempted when the database is unavailable.
    """

    def __init__(
        self,
        dsn: str,
        *,
        ttl_seconds: float = 600.0,
        token_factory: Callable[[], str] | None = None,
    ) -> None:
        if not str(dsn or "").strip():
            raise ValueError("外部写入审批存储需要 PostgreSQL DSN")
        if ttl_seconds <= 0:
            raise ValueError("approval ttl_seconds must be positive")
        self._dsn = dsn
        self.ttl_seconds = float(ttl_seconds)
        self._token_factory = token_factory or (
            lambda: "aw_" + secrets.token_urlsafe(24)
        )

    def _run(self, operation: Callable[[Any], T]) -> T:
        try:
            with database_session(self._dsn) as connection:
                return operation(connection)
        except ExternalWriteApprovalError:
            raise
        except Exception as error:
            # Do not include a DSN or driver message in a model-facing error.
            logger.warning(
                "external_write_approval_store_unavailable error_type=%s",
                type(error).__name__,
            )
            raise ExternalWriteApprovalError(
                "外部写入审批存储暂不可用，工具调用未执行"
            ) from error

    @staticmethod
    def _snapshot(row: Mapping[str, Any]) -> ExternalWriteApproval:
        raw_arguments = row["arguments_json"]
        return ExternalWriteApproval(
            approval_id=row["approval_id"],
            run_id=row["run_id"],
            tool_name=row["tool_name"],
            arguments=json.loads(raw_arguments) if raw_arguments is not None else {},
            arguments_digest=row["arguments_digest"],
            created_at=row["created_at"].timestamp(),
            expires_at=row["expires_at"].timestamp(),
            status=row["status"],
            approver=row["approver"] or None,
            decided_at=(
                row["decided_at"].timestamp() if row["decided_at"] is not None else None
            ),
            consumed_at=(
                row["consumed_at"].timestamp()
                if row["consumed_at"] is not None
                else None
            ),
        )

    @staticmethod
    def _audit(
        connection: Any,
        *,
        event_type: str,
        approval_id: str | None,
        run_id: str,
        tool_name: str,
        arguments_digest: str,
        status: str | None,
        denied_reference: str | None = None,
        actor: str = "",
        reason: str = "",
    ) -> None:
        connection.execute(
            f"""
            INSERT INTO {_EVENTS}(
                approval_id, run_id, tool_name, arguments_digest,
                event_type, status, actor, reason, subject, denied_reference
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                approval_id,
                run_id,
                tool_name,
                arguments_digest,
                event_type,
                status,
                actor or audit_actor(),
                reason,
                approval_subject(),
                denied_reference,
            ),
        )

    def _audit_row(
        self,
        connection: Any,
        row: Mapping[str, Any],
        event_type: str,
        *,
        status: str | None = None,
        actor: str = "",
        reason: str = "",
    ) -> None:
        self._audit(
            connection,
            event_type=event_type,
            approval_id=row["approval_id"],
            run_id=row["run_id"],
            tool_name=row["tool_name"],
            arguments_digest=row["arguments_digest"],
            status=status or row["status"],
            actor=actor,
            reason=reason,
        )

    @staticmethod
    def _digest(run_id: str, tool_name: str, canonical_arguments: str) -> str:
        return write_arguments_digest(run_id, tool_name, canonical_arguments)

    def _expire_scope(
        self,
        connection: Any,
        *,
        run_id: str,
        tool_name: str,
        arguments_digest: str,
    ) -> None:
        rows = connection.execute(
            f"""
            UPDATE {_APPROVALS}
            SET status = 'expired', arguments_json = NULL
            WHERE run_id = %s AND tool_name = %s AND arguments_digest = %s AND subject = %s
              AND status IN ('pending', 'approved') AND expires_at <= NOW()
            RETURNING *
            """,
            (run_id, tool_name, arguments_digest, approval_subject()),
        ).fetchall()
        for row in rows:
            self._audit_row(
                connection, row, "write_approval_expired", status="expired"
            )

    def _expire_one(self, connection: Any, approval_id: str) -> None:
        rows = connection.execute(
            f"""
            UPDATE {_APPROVALS}
            SET status = 'expired', arguments_json = NULL
            WHERE approval_id = %s AND subject = %s
              AND status IN ('pending', 'approved') AND expires_at <= NOW()
            RETURNING *
            """,
            (approval_id, approval_subject()),
        ).fetchall()
        for row in rows:
            self._audit_row(
                connection, row, "write_approval_expired", status="expired"
            )

    def _expire_locked(self, connection: Any, row: Mapping[str, Any]) -> Mapping[str, Any]:
        """Expire a row already locked FOR UPDATE, preserving its audit event."""
        updated = connection.execute(
            f"""
            UPDATE {_APPROVALS}
            SET status = 'expired', arguments_json = NULL
            WHERE approval_id = %s AND status IN ('pending', 'approved')
              AND expires_at <= NOW()
            RETURNING *
            """,
            (row["approval_id"],),
        ).fetchone()
        if updated is None:
            return row
        self._audit_row(connection, updated, "write_approval_expired", status="expired")
        return updated

    def request(
        self,
        *,
        run_id: str,
        tool_name: str,
        arguments: Mapping[str, Any],
    ) -> ExternalWriteApproval:
        scope = str(run_id or "").strip()
        tool = str(tool_name or "").strip()
        if not scope or not tool:
            raise ExternalWriteApprovalError("外部写入缺少可绑定的 run_id 或工具名")
        if not isinstance(arguments, Mapping):
            raise ExternalWriteApprovalError("外部写入参数必须是键值对象")
        try:
            canonical = canonical_write_arguments(arguments)
        except (TypeError, ValueError) as error:
            raise ExternalWriteApprovalError("外部写入参数无法规范化") from error
        digest = self._digest(scope, tool, canonical)
        approval_id = self._token_factory()
        if not approval_id:
            raise ExternalWriteApprovalError("无法生成唯一的外部写入确认编号")

        def operation(connection: Any) -> ExternalWriteApproval:
            # Two workers requesting an identical pending write must return the
            # same id. The advisory lock serializes only this scope's requests;
            # the partial unique index is the database-level invariant.
            connection.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (digest,),
            )
            self._expire_scope(
                connection,
                run_id=scope,
                tool_name=tool,
                arguments_digest=digest,
            )
            existing = connection.execute(
                f"""
                SELECT * FROM {_APPROVALS}
                WHERE run_id = %s AND tool_name = %s
                  AND arguments_digest = %s AND subject = %s AND status = 'pending'
                """,
                (scope, tool, digest, approval_subject()),
            ).fetchone()
            if existing is not None:
                return self._snapshot(existing)
            inserted = connection.execute(
                f"""
                INSERT INTO {_APPROVALS}(
                    approval_id, subject, run_id, tool_name, arguments_digest,
                    arguments_json, status, created_at, expires_at
                )
                VALUES (
                    %s, %s, %s, %s, %s, %s, 'pending', NOW(),
                    NOW() + make_interval(secs => %s)
                )
                RETURNING *
                """,
                (approval_id, approval_subject(), scope, tool, digest, canonical, self.ttl_seconds),
            ).fetchone()
            self._audit_row(connection, inserted, "write_approval_requested")
            return self._snapshot(inserted)

        return self._run(operation)

    def get(self, approval_id: str) -> ExternalWriteApproval | None:
        identifier = str(approval_id)

        def operation(connection: Any) -> ExternalWriteApproval | None:
            self._expire_one(connection, identifier)
            row = connection.execute(
                f"SELECT * FROM {_APPROVALS} WHERE approval_id = %s AND subject = %s",
                (identifier, approval_subject()),
            ).fetchone()
            if row is None:
                audit_approval_denial(identifier, "get")
                return None
            return self._snapshot(row)

        return self._run(operation)

    def pending(self, *, run_id: str | None = None) -> list[ExternalWriteApproval]:
        def operation(connection: Any) -> list[ExternalWriteApproval]:
            if run_id is None:
                due = connection.execute(
                    f"""
                    UPDATE {_APPROVALS}
                    SET status = 'expired', arguments_json = NULL
                    WHERE subject = %s AND status IN ('pending', 'approved') AND expires_at <= NOW()
                    RETURNING *
                    """, (approval_subject(),)
                ).fetchall()
            else:
                due = connection.execute(
                    f"""
                    UPDATE {_APPROVALS}
                    SET status = 'expired', arguments_json = NULL
                    WHERE run_id = %s AND subject = %s
                      AND status IN ('pending', 'approved') AND expires_at <= NOW()
                    RETURNING *
                    """,
                    (run_id, approval_subject()),
                ).fetchall()
            for row in due:
                self._audit_row(
                    connection, row, "write_approval_expired", status="expired"
                )
            if run_id is None:
                rows = connection.execute(
                    f"""
                    SELECT * FROM {_APPROVALS}
                    WHERE subject = %s AND status = 'pending' ORDER BY created_at, approval_id
                    """, (approval_subject(),)
                ).fetchall()
            else:
                rows = connection.execute(
                    f"""
                    SELECT * FROM {_APPROVALS}
                    WHERE status = 'pending' AND run_id = %s AND subject = %s
                    ORDER BY created_at, approval_id
                    """,
                    (run_id, approval_subject()),
                ).fetchall()
            return [self._snapshot(row) for row in rows]

        return self._run(operation)

    def _decide(
        self,
        approval_id: str,
        *,
        approver: str,
        status: str,
    ) -> ExternalWriteApproval:
        actor = str(approver or "").strip()
        if not actor:
            raise ExternalWriteApprovalError("用户确认记录必须包含可信的确认来源")
        identifier = str(approval_id)

        def operation(
            connection: Any,
        ) -> tuple[ExternalWriteApproval | None, str | None]:
            row = connection.execute(
                f"SELECT * FROM {_APPROVALS} WHERE approval_id = %s AND subject = %s FOR UPDATE",
                (identifier, approval_subject()),
            ).fetchone()
            if row is None:
                return None, "unknown"
            row = self._expire_locked(connection, row)
            if row["status"] != "pending":
                # Return after expiry/event rather than raising inside the
                # transaction, so the expired transition is committed.
                return None, str(row["status"])
            raw_arguments = row["arguments_json"] if status == "approved" else None
            updated = connection.execute(
                f"""
                UPDATE {_APPROVALS}
                SET status = %s, approver = %s, decided_at = NOW(),
                    arguments_json = %s
                WHERE approval_id = %s
                RETURNING *
                """,
                (status, actor, raw_arguments, identifier),
            ).fetchone()
            self._audit_row(
                connection,
                updated,
                (
                    "write_approval_granted"
                    if status == "approved"
                    else "write_approval_rejected"
                ),
                actor=actor,
            )
            return self._snapshot(updated), None

        decided, error = self._run(operation)
        if error == "unknown":
            audit_approval_denial(identifier, status)
            raise ExternalWriteApprovalError("未知的外部写入确认编号")
        if error is not None:
            raise ExternalWriteApprovalError(
                f"请求已处于 {error} 状态，不能再次决定"
            )
        assert decided is not None
        return decided

    def confirm(self, approval_id: str, *, approver: str) -> ExternalWriteApproval:
        """Grant one pending request. Only trusted application code calls this."""
        return self._decide(approval_id, approver=approver, status="approved")

    def reject(self, approval_id: str, *, approver: str) -> ExternalWriteApproval:
        return self._decide(approval_id, approver=approver, status="rejected")

    def record_grant_denial(
        self, approval_id: str, *, run_id: str, tool_name: str, arguments: Mapping[str, Any],
    ) -> None:
        def operation(connection: Any) -> None:
            row = connection.execute(
                f"SELECT * FROM {_APPROVALS} WHERE approval_id = %s AND subject = %s",
                (approval_id, approval_subject()),
            ).fetchone()
            if row is not None:
                self._audit_row(
                    connection, row, "write_approval_binding_denied", reason="missing_tool_grant",
                )
                return
            self._audit(
                connection, event_type="write_approval_binding_denied", approval_id=None,
                denied_reference=denial_reference(approval_id), run_id=run_id, tool_name=tool_name,
                arguments_digest=self._digest(run_id, tool_name, canonical_write_arguments(arguments)),
                status=None, reason="unknown_or_unowned",
            )

        self._run(operation)

    def consume(
        self,
        approval_id: str,
        *,
        run_id: str,
        tool_name: str,
        arguments: Mapping[str, Any],
    ) -> str | None:
        """Atomically consume the bound grant; return an error text if denied."""
        identifier = str(approval_id)
        try:
            canonical = canonical_write_arguments(arguments)
        except (TypeError, ValueError):
            return "外部写入参数无法规范化"
        expected_scope = str(run_id or "").strip()
        expected_tool = str(tool_name or "").strip()
        expected_digest = self._digest(expected_scope, expected_tool, canonical)

        def operation(connection: Any) -> str | None:
            row = connection.execute(
                f"SELECT * FROM {_APPROVALS} WHERE approval_id = %s AND subject = %s FOR UPDATE",
                (identifier, approval_subject()),
            ).fetchone()
            if row is None:
                self._audit(
                    connection, event_type="write_approval_binding_denied",
                    approval_id=None, denied_reference=denial_reference(identifier),
                    run_id=expected_scope, tool_name=expected_tool, arguments_digest=expected_digest,
                    status=None, reason="unknown_or_unowned",
                )
                return "确认编号无效"
            row = self._expire_locked(connection, row)
            status = row["status"]
            if status == "pending":
                return "等待用户确认"
            if status == "rejected":
                return "用户已拒绝该写入"
            if status == "expired":
                return "用户确认已过期"
            if status == "consumed":
                return "确认编号已使用，不能重放"
            if (
                row["run_id"] != expected_scope
                or row["tool_name"] != expected_tool
                or row["arguments_digest"] != expected_digest
            ):
                self._audit_row(
                    connection,
                    row,
                    "write_approval_binding_denied",
                    reason="scope_tool_or_arguments",
                )
                return "确认内容与本次写入不匹配"
            # Acquire the row lock, then durably consume and audit before the
            # transaction commits and before ToolRuntime can run any handler.
            updated = connection.execute(
                f"""
                UPDATE {_APPROVALS}
                SET status = 'consumed', consumed_at = NOW(), arguments_json = NULL
                WHERE approval_id = %s AND status = 'approved'
                RETURNING *
                """,
                (identifier,),
            ).fetchone()
            if updated is None:
                return "确认编号已使用，不能重放"
            self._audit_row(
                connection,
                updated,
                "write_approval_consumed",
                actor=str(row["approver"] or ""),
            )
            return None

        return self._run(operation)

    def audit_events(
        self,
        *,
        approval_id: str | None = None,
        run_id: str | None = None,
        limit: int = 1000,
    ) -> tuple[dict[str, Any], ...]:
        """Read bounded sanitized events, oldest first within the latest window."""
        bounded = max(1, min(int(limit), 5000))
        clauses: list[str] = []
        parameters: list[Any] = []
        if current.get(None):
            clauses.append("subject = %s")
            parameters.append(approval_subject())
        if approval_id is not None:
            clauses.append("(approval_id = %s OR denied_reference = %s)")
            parameters.extend([str(approval_id), denial_reference(str(approval_id))])
        if run_id is not None:
            clauses.append("run_id = %s")
            parameters.append(str(run_id))
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        parameters.append(bounded)

        def operation(connection: Any) -> tuple[dict[str, Any], ...]:
            rows = connection.execute(
                f"""
                SELECT * FROM {_EVENTS} {where}
                ORDER BY event_id DESC LIMIT %s
                """,
                tuple(parameters),
            ).fetchall()
            events: list[dict[str, Any]] = []
            for row in reversed(rows):
                entry: dict[str, Any] = {
                    "event": row["event_type"],
                    "approval_id": row["approval_id"] or row["denied_reference"],
                    "subject": row["subject"],
                    "run_id": row["run_id"],
                    "tool": row["tool_name"],
                    "arguments_digest": row["arguments_digest"],
                    "status": row["status"] or "denied",
                    "timestamp": row["occurred_at"].timestamp(),
                }
                if row["actor"]:
                    entry["actor"] = row["actor"]
                if row["reason"]:
                    entry["reason"] = row["reason"]
                events.append(entry)
            return tuple(events)

        return self._run(operation)

    @property
    def events(self) -> tuple[dict[str, Any], ...]:
        return self.audit_events()
