"""Execution-layer, user-bound approval for external write tools.

This module is the trusted host boundary for future external-write connectors.
The model can request an action, but it cannot approve it: only application
code with access to ``confirm``/``reject`` can change a pending request. A grant
is bound to one run, one registered tool and one canonical argument payload,
expires, and can be consumed once. No external-write tool is registered today;
the runtime still fails closed unless a connector supplies this gate.

The default gate keeps records in process memory. Production connectors must
supply a durable/transactional implementation (or persist the emitted audit
events) before relying on approvals across workers or restarts. Audit events
contain identifiers and a payload digest, never the raw write arguments.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import logging
import os
import re
import secrets
import threading
import time
from typing import Any, Callable, Mapping, Protocol

from styleforge.security.principal import current


class ExternalWriteApprovalError(ValueError):
    """A trusted caller attempted an invalid approval transition."""


def approval_subject() -> str:
    """Keep trusted local host calls separate from authenticated user requests."""
    principal = current.get(None)
    if principal and principal.owner:
        return json.dumps([principal.mode, principal.owner], ensure_ascii=False)
    if "STYLEFORGE_TOKEN_DIGESTS" in os.environ or "STYLEFORGE_LOCAL_OWNER" in os.environ:
        raise ExternalWriteApprovalError("缺少审批主体")
    if principal is not None:
        raise ExternalWriteApprovalError("外部写入需要已绑定用户")
    return "host"


def audit_actor() -> str:
    principal = current.get(None)
    return (principal.owner or "unbound") if principal else "host"


def audit_approval_denial(identifier: str, operation: str) -> None:
    logging.getLogger(__name__).info(
        "security.approval actor=%s tool=approval.%s resource=%s decision=denied reason=unknown_or_unowned",
        json.dumps(audit_actor()), operation, denial_reference(identifier),
    )


def denial_reference(identifier: str) -> str:
    """Never retain arbitrary text or credentials supplied as an invalid handle."""
    if re.fullmatch(r"[a-zA-Z]{1,12}", identifier):
        return identifier
    return "sha256:" + hashlib.sha256(identifier.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class ExternalWriteApproval:
    """Immutable view of one pending or decided write request."""

    approval_id: str
    run_id: str
    tool_name: str
    arguments: dict[str, Any]
    arguments_digest: str
    created_at: float
    expires_at: float
    status: str
    approver: str | None = None
    decided_at: float | None = None
    consumed_at: float | None = None


@dataclass
class _WriteApprovalRecord:
    subject: str
    approval_id: str
    run_id: str
    tool_name: str
    arguments: dict[str, Any]
    arguments_digest: str
    created_at: float
    expires_at: float
    status: str = "pending"
    approver: str | None = None
    decided_at: float | None = None
    consumed_at: float | None = None

    def snapshot(self) -> ExternalWriteApproval:
        return ExternalWriteApproval(
            approval_id=self.approval_id,
            run_id=self.run_id,
            tool_name=self.tool_name,
            arguments=dict(self.arguments),
            arguments_digest=self.arguments_digest,
            created_at=self.created_at,
            expires_at=self.expires_at,
            status=self.status,
            approver=self.approver,
            decided_at=self.decided_at,
            consumed_at=self.consumed_at,
        )


def canonical_write_arguments(arguments: Mapping[str, Any]) -> str:
    """Stable JSON used for binding and audit; callers pass validated fields."""
    return json.dumps(
        dict(arguments),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def write_arguments_digest(
    run_id: str,
    tool_name: str,
    canonical_arguments: str,
) -> str:
    """Bind a request to its run, tool, and canonical argument payload."""
    material = json.dumps(
        [approval_subject(), run_id, tool_name, canonical_arguments],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class ExternalWriteApprovalGateProtocol(Protocol):
    """Structural contract for in-memory and durable host approval gates."""

    def request(
        self,
        *,
        run_id: str,
        tool_name: str,
        arguments: Mapping[str, Any],
    ) -> ExternalWriteApproval: ...

    def get(self, approval_id: str) -> ExternalWriteApproval | None: ...

    def pending(self, *, run_id: str | None = None) -> list[ExternalWriteApproval]: ...

    def confirm(self, approval_id: str, *, approver: str) -> ExternalWriteApproval: ...

    def reject(self, approval_id: str, *, approver: str) -> ExternalWriteApproval: ...

    def consume(
        self,
        approval_id: str,
        *,
        run_id: str,
        tool_name: str,
        arguments: Mapping[str, Any],
    ) -> str | None: ...


class ExternalWriteApprovalGate:
    """Hold server-side write requests until a trusted host confirms them."""

    def __init__(
        self,
        *,
        ttl_seconds: float = 600.0,
        clock: Callable[[], float] = time.time,
        token_factory: Callable[[], str] | None = None,
        audit_sink: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("approval ttl_seconds must be positive")
        self.ttl_seconds = float(ttl_seconds)
        self._clock = clock
        self._token_factory = token_factory or (lambda: "aw_" + secrets.token_urlsafe(24))
        self._audit_sink = audit_sink
        self._lock = threading.RLock()
        self._records: dict[str, _WriteApprovalRecord] = {}
        self._events: list[dict[str, Any]] = []

    @property
    def events(self) -> tuple[dict[str, Any], ...]:
        """Sanitized in-process audit trail, in event order."""
        with self._lock:
            subject = approval_subject() if current.get(None) else None
            return tuple(dict(e) for e in self._events if subject is None or e["subject"] == subject)

    def _audit(
        self,
        event: str,
        record: _WriteApprovalRecord,
        *,
        actor: str | None = None,
        reason: str | None = None,
    ) -> None:
        entry: dict[str, Any] = {
            "event": event,
            "approval_id": record.approval_id,
            "run_id": record.run_id,
            "tool": record.tool_name,
            "arguments_digest": record.arguments_digest,
            "status": record.status,
            "timestamp": self._clock(),
        }
        entry["actor"] = actor or audit_actor()
        entry["subject"] = record.subject
        if reason is not None:
            entry["reason"] = reason
        self._emit(entry)

    def _emit(self, entry: dict[str, Any]) -> None:
        self._events.append(entry)
        if self._audit_sink is not None:
            self._audit_sink(dict(entry))

    @staticmethod
    def _digest(run_id: str, tool_name: str, canonical_arguments: str) -> str:
        return write_arguments_digest(run_id, tool_name, canonical_arguments)

    def _expire(self, record: _WriteApprovalRecord, now: float) -> bool:
        if record.status in {"pending", "approved"} and now >= record.expires_at:
            record.status = "expired"
            self._audit("write_approval_expired", record)
            return True
        return False

    def request(
        self,
        *,
        run_id: str,
        tool_name: str,
        arguments: Mapping[str, Any],
    ) -> ExternalWriteApproval:
        """Create (or return the existing) pending request for this exact write.

        Repeating the same model tool call is idempotent while it is pending, so
        an Agent retry cannot flood the user with duplicate prompts. A changed
        argument payload always receives a separate approval identifier.
        """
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
        subject = approval_subject()
        with self._lock:
            now = self._clock()
            for existing in self._records.values():
                if existing.subject != subject:
                    continue
                self._expire(existing, now)
                if (
                    existing.status == "pending"
                    and existing.run_id == scope
                    and existing.tool_name == tool
                    and existing.arguments_digest == digest
                ):
                    return existing.snapshot()
            approval_id = self._token_factory()
            if not approval_id or approval_id in self._records:
                raise ExternalWriteApprovalError("无法生成唯一的外部写入确认编号")
            record = _WriteApprovalRecord(
                subject=subject,
                approval_id=approval_id,
                run_id=scope,
                tool_name=tool,
                arguments=dict(arguments),
                arguments_digest=digest,
                created_at=now,
                expires_at=now + self.ttl_seconds,
            )
            self._records[approval_id] = record
            self._audit("write_approval_requested", record)
            return record.snapshot()

    def get(self, approval_id: str) -> ExternalWriteApproval | None:
        """Return safe metadata and exact preview arguments for the host UI."""
        with self._lock:
            record = self._records.get(str(approval_id))
            if record is None or record.subject != approval_subject():
                audit_approval_denial(str(approval_id), "get")
                return None
            self._expire(record, self._clock())
            return record.snapshot()

    def pending(self, *, run_id: str | None = None) -> list[ExternalWriteApproval]:
        """List requests for host confirmation; not exposed as a model tool."""
        with self._lock:
            subject = approval_subject()
            now = self._clock()
            for record in self._records.values():
                if record.subject == subject:
                    self._expire(record, now)
            return [
                record.snapshot()
                for record in self._records.values()
                if record.subject == subject and record.status == "pending"
                and (run_id is None or record.run_id == run_id)
            ]

    def _decide(self, approval_id: str, *, approver: str, status: str) -> ExternalWriteApproval:
        actor = str(approver or "").strip()
        if not actor:
            raise ExternalWriteApprovalError("用户确认记录必须包含可信的确认来源")
        with self._lock:
            record = self._records.get(str(approval_id))
            if record is None or record.subject != approval_subject():
                audit_approval_denial(str(approval_id), status)
                raise ExternalWriteApprovalError("未知的外部写入确认编号")
            now = self._clock()
            self._expire(record, now)
            if record.status != "pending":
                raise ExternalWriteApprovalError(f"请求已处于 {record.status} 状态，不能再次决定")
            record.status = status
            record.approver = actor
            record.decided_at = now
            self._audit(
                "write_approval_granted" if status == "approved" else "write_approval_rejected",
                record,
                actor=actor,
            )
            return record.snapshot()

    def confirm(self, approval_id: str, *, approver: str) -> ExternalWriteApproval:
        """Grant exactly one pending request. Only trusted application code calls this."""
        return self._decide(approval_id, approver=approver, status="approved")

    def reject(self, approval_id: str, *, approver: str) -> ExternalWriteApproval:
        return self._decide(approval_id, approver=approver, status="rejected")

    def record_grant_denial(
        self, approval_id: str, *, run_id: str, tool_name: str, arguments: Mapping[str, Any],
    ) -> None:
        with self._lock:
            record = self._records.get(approval_id)
            if record is not None and record.subject == approval_subject():
                self._audit("write_approval_binding_denied", record, reason="missing_tool_grant")
                return
            self._emit({
                "event": "write_approval_binding_denied",
                "approval_id": denial_reference(approval_id),
                "actor": audit_actor(), "subject": approval_subject(),
                "run_id": run_id, "tool": tool_name, "status": "denied",
                "reason": "unknown_or_unowned", "timestamp": self._clock(),
                "arguments_digest": self._digest(run_id, tool_name, canonical_write_arguments(arguments)),
            })

    def consume(
        self,
        approval_id: str,
        *,
        run_id: str,
        tool_name: str,
        arguments: Mapping[str, Any],
    ) -> str | None:
        """Atomically consume a grant; return ``None`` only for the bound write."""
        try:
            canonical = canonical_write_arguments(arguments)
        except (TypeError, ValueError):
            return "外部写入参数无法规范化"
        with self._lock:
            record = self._records.get(str(approval_id))
            if record is None or record.subject != approval_subject():
                self._emit({
                    "event": "write_approval_binding_denied",
                    "approval_id": denial_reference(str(approval_id)),
                    "actor": audit_actor(), "subject": approval_subject(),
                    "run_id": run_id, "tool": tool_name, "status": "denied",
                    "reason": "unknown_or_unowned", "timestamp": self._clock(),
                    "arguments_digest": self._digest(run_id, tool_name, canonical),
                })
                return "确认编号无效"
            now = self._clock()
            self._expire(record, now)
            if record.status == "pending":
                return "等待用户确认"
            if record.status == "rejected":
                return "用户已拒绝该写入"
            if record.status == "expired":
                return "用户确认已过期"
            if record.status == "consumed":
                return "确认编号已使用，不能重放"
            expected_scope = str(run_id or "").strip()
            expected_tool = str(tool_name or "").strip()
            expected_digest = self._digest(expected_scope, expected_tool, canonical)
            if (
                record.run_id != expected_scope
                or record.tool_name != expected_tool
                or record.arguments_digest != expected_digest
            ):
                self._audit("write_approval_binding_denied", record, reason="scope_tool_or_arguments")
                return "确认内容与本次写入不匹配"
            # Consume before any handler can run: a failed or timed-out external
            # attempt is never silently replayed under the same approval.
            record.status = "consumed"
            record.consumed_at = now
            self._audit("write_approval_consumed", record, actor=record.approver)
            return None
