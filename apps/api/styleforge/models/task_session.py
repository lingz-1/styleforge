"""Authoritative, versioned state for one session-owned business task."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class TaskPhase(str, Enum):
    READY = "ready"
    NEED_USER = "need_user"
    COMPLETED = "completed"
    INFEASIBLE = "infeasible"
    FAILED = "failed"


class TaskSessionState(BaseModel):
    """Single source of truth for routing, continuation, and recovery.

    Version 2 owns the business anchors that were previously scattered across
    ``active_task_*`` mirrors and the top-level session context.  Top-level
    outfit fields may still exist as a UI/session view, but routing and task
    continuation must read this object.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["styleforge.task-session.v2"] = "styleforge.task-session.v2"
    version: int = Field(default=1, ge=1)
    task_id: str = ""
    last_completed_run_id: str = ""
    task_type: str = ""
    phase: TaskPhase = TaskPhase.READY
    original_request: str = ""
    task_spec: dict[str, Any] = Field(default_factory=dict)
    extracted: dict[str, Any] = Field(default_factory=dict)
    constraints: list[dict[str, Any]] = Field(default_factory=list)
    disclosed_facts: list[str] = Field(default_factory=list)
    pending_question: str = ""
    pending_field: str = ""
    max_results: int = Field(default=3, ge=1, le=10)
    status: str = ""
    evidence_refs: list[str] = Field(default_factory=list)
    output_contract: dict[str, Any] = Field(default_factory=dict)
    anchor_item_ids: list[str] = Field(default_factory=list)
    recent_item_looks: list[list[str]] = Field(default_factory=list)
    current_outfit_id: str = ""
    current_item_ids: list[str] = Field(default_factory=list)
    current_candidates: list[dict[str, Any]] = Field(default_factory=list)
    adjustment_ledger: list[dict[str, Any]] = Field(default_factory=list)
    candidate_item: dict[str, Any] | None = None

    @property
    def owns_next_turn(self) -> bool:
        return self.phase is TaskPhase.NEED_USER


def task_session_from_context(
    context: Mapping[str, Any] | None,
) -> TaskSessionState | None:
    """Read the authoritative state, migrating only the retired v1 object."""
    source = context or {}
    raw = source.get("active_task_state")
    if isinstance(raw, Mapping):
        data = dict(raw)
        if data.get("schema_version") == "styleforge.task-session.v1":
            data["schema_version"] = "styleforge.task-session.v2"
            data.setdefault("anchor_item_ids", list(source.get("selected_item_ids") or []))
            data.setdefault("current_outfit_id", str(source.get("current_outfit_id") or ""))
            data.setdefault("current_item_ids", list(source.get("current_item_ids") or []))
            data.setdefault("current_candidates", list(source.get("current_candidates") or []))
            data.setdefault("adjustment_ledger", list(source.get("adjustment_ledger") or []))
            candidate = source.get("candidate_item")
            data.setdefault("candidate_item", dict(candidate) if isinstance(candidate, Mapping) else None)
        # Early v2 fixtures used the pre-enum phase name and stored human
        # constraint notes as strings. Normalize only these known legacy
        # shapes; other invalid state remains rejected by Pydantic.
        if data.get("phase") == "awaiting_user":
            data["phase"] = TaskPhase.NEED_USER.value
        task_spec = data.get("task_spec")
        if isinstance(task_spec, Mapping):
            normalized_spec = dict(task_spec)
            original_request = str(data.get("original_request") or "").strip()
            if original_request and not str(normalized_spec.get("request") or "").strip():
                normalized_spec["request"] = original_request
            if data.get("task_type") and not normalized_spec.get("task_type"):
                normalized_spec["task_type"] = data["task_type"]
            data["task_spec"] = normalized_spec
        constraints = data.get("constraints")
        if isinstance(constraints, list):
            data["constraints"] = [
                (
                    dict(row)
                    if isinstance(row, Mapping)
                    else {"source_text": row.strip(), "source": "legacy_session"}
                )
                for row in constraints
                if isinstance(row, Mapping) or (isinstance(row, str) and row.strip())
            ]
        try:
            return TaskSessionState.model_validate(data)
        except ValidationError:
            return None
    return None


def reduce_task_session(
    context: Mapping[str, Any] | None,
    payload: Mapping[str, Any],
    *,
    request: str,
    fallback_max_results: int,
    selected_item_id: str = "",
    candidate_input: Mapping[str, Any] | None = None,
) -> TaskSessionState:
    """Reduce one completed API turn into the next authoritative task state."""
    previous = task_session_from_context(context)
    task_type = str(payload.get("task_type") or "")
    route = payload.get("route") if isinstance(payload.get("route"), Mapping) else {}
    extracted = route.get("extracted") if isinstance(route, Mapping) else {}
    extracted = dict(extracted or {})
    spec = extracted.get("task_spec")
    spec = dict(spec or {})
    result = payload.get("result") if isinstance(payload.get("result"), Mapping) else {}
    status = str(payload.get("status") or result.get("status") or "")
    if not status and any(
        result.get(key)
        for key in (
            "structured_result",
            "recommendations",
            "alternatives",
            "sample_outfits",
            "wardrobe_matches",
            "gaps",
        )
    ):
        status = "completed"
    phase = {
        "needs_clarification": TaskPhase.NEED_USER,
        "completed": TaskPhase.COMPLETED,
        "infeasible": TaskPhase.INFEASIBLE,
        "failed": TaskPhase.FAILED,
    }.get(status, TaskPhase.READY)
    route_reason = str(route.get("reason") or "") if isinstance(route, Mapping) else ""
    continues_previous = bool(
        previous
        and previous.task_type == task_type
        and (
            previous.owns_next_turn
            or route_reason == "hybrid_route:session_task_resume"
            or (
                task_type == "outfit_modify"
                and bool(previous.current_outfit_id or previous.current_item_ids)
            )
        )
    )
    structured = result.get("structured_result") if isinstance(result, Mapping) else {}
    target_count = (
        structured.get("target_outfit_count")
        if isinstance(structured, Mapping)
        else None
    )
    resolved_max_results = (
        int(target_count)
        if isinstance(target_count, int) and 1 <= target_count <= 10
        else fallback_max_results
    )
    disclosed = list(previous.disclosed_facts) if continues_previous and previous else []
    if continues_previous and request.strip() and request.strip() not in disclosed:
        disclosed.append(request.strip())
    original_request = (
        previous.original_request
        if continues_previous and previous and previous.original_request
        else str(spec.get("request") or request).split("\n本轮补充：", 1)[0].strip()
    )
    pending_question = str(
        result.get("clarification_question") or result.get("message") or ""
    ).strip() if phase is TaskPhase.NEED_USER else ""
    evidence = payload.get("evidence") or result.get("evidence") or []
    evidence_refs = [
        str(row.get("source_id") or row.get("entry_id") or row.get("source") or "")
        for row in evidence if isinstance(row, Mapping)
    ]
    anchor_item_ids: list[str] = []
    anchor = result.get("anchor_item") if isinstance(result, Mapping) else None
    if task_type == "item_advice" and selected_item_id:
        anchor_item_ids = [selected_item_id]
    elif isinstance(anchor, Mapping) and anchor.get("item_id"):
        anchor_item_ids = [str(anchor["item_id"])]
    elif continues_previous and previous:
        anchor_item_ids = list(previous.anchor_item_ids)
    current_outfit_id = str(
        (context or {}).get("current_outfit_id")
        or (previous.current_outfit_id if continues_previous and previous else "")
    )
    recent_looks: list[list[str]] = []
    if task_type == "item_advice" and anchor_item_ids:
        if previous and previous.task_type == task_type and previous.anchor_item_ids == anchor_item_ids:
            recent_looks.extend(previous.recent_item_looks)
        for row in result.get("sample_outfits") or []:
            ids = sorted(set(row.get("item_ids") or []))
            if anchor_item_ids[0] in ids:
                recent_looks = [look for look in recent_looks if look != ids] + [ids]
    current_item_ids = list(
        (context or {}).get("current_item_ids")
        or (previous.current_item_ids if continues_previous and previous else [])
    )
    current_candidates = list(
        (context or {}).get("current_candidates")
        or (previous.current_candidates if continues_previous and previous else [])
    )
    # The typed active task is authoritative.  A legacy top-level ledger may
    # still contain only the seeded pre-task snapshot; preferring that stale
    # mirror after NEED_USER would silently discard completed modifications and
    # allow a later turn to reintroduce an item the user already removed.
    adjustment_ledger = list(
        previous.adjustment_ledger
        if continues_previous and previous
        else (context or {}).get("adjustment_ledger") or []
    )
    if task_type == "outfit_modify" and phase is TaskPhase.COMPLETED:
        alternatives = result.get("alternatives") or []
        first_alternative = alternatives[0] if alternatives and isinstance(alternatives[0], Mapping) else {}
        adjustment_ledger.append({
            "request": request.strip(),
            "outfit_id": current_outfit_id,
            "source_outfit_id": str(
                first_alternative.get("source_outfit_id")
                or result.get("source_outfit_id")
                or ""
            ),
            "item_ids": list(first_alternative.get("item_ids") or current_item_ids),
            "replaced_item_ids": list(result.get("replaced_item_ids") or []),
            "added_item_ids": list(result.get("added_item_ids") or []),
            "target_slot": str(result.get("target_slot") or ""),
        })
        adjustment_ledger = adjustment_ledger[-20:]
    candidate_item = result.get("candidate_item") if isinstance(result, Mapping) else None
    if task_type == "wardrobe_compatibility" and candidate_input:
        candidate_item = dict(candidate_input)
    if not isinstance(candidate_item, Mapping):
        candidate_item = (context or {}).get("candidate_item")
    if not isinstance(candidate_item, Mapping) and continues_previous and previous:
        candidate_item = previous.candidate_item
    return TaskSessionState(
        version=(previous.version + 1 if continues_previous and previous else 1),
        task_id=(
            previous.task_id
            if continues_previous and previous and previous.task_id
            else str(payload.get("run_id") or "")
        ),
        last_completed_run_id=(
            str(payload.get("run_id") or "")
            if phase is TaskPhase.COMPLETED
            else (previous.last_completed_run_id if previous else "")
        ),
        task_type=task_type,
        phase=phase,
        original_request=original_request,
        task_spec=spec,
        extracted=extracted,
        constraints=list(extracted.get("item_constraints") or []),
        disclosed_facts=disclosed,
        pending_question=pending_question,
        pending_field=str(extracted.get("pending_field") or "") if phase is TaskPhase.NEED_USER else "",
        max_results=resolved_max_results,
        status=status,
        evidence_refs=list(dict.fromkeys(value for value in evidence_refs if value)),
        output_contract={
            "task_type": task_type,
            "target_count": resolved_max_results,
            "allowed_status": status,
        },
        anchor_item_ids=list(dict.fromkeys(anchor_item_ids)),
        recent_item_looks=recent_looks[-6:],
        current_outfit_id=current_outfit_id,
        current_item_ids=list(dict.fromkeys(str(value) for value in current_item_ids if value)),
        current_candidates=[dict(value) for value in current_candidates if isinstance(value, Mapping)],
        adjustment_ledger=[dict(value) for value in adjustment_ledger if isinstance(value, Mapping)],
        candidate_item=dict(candidate_item) if isinstance(candidate_item, Mapping) else None,
    )


def bind_task_session(
    context: Mapping[str, Any], state: TaskSessionState,
) -> dict[str, Any]:
    """Persist one authoritative task state and remove retired flat mirrors."""
    updated = dict(context)
    updated["active_task_state"] = state.model_dump(mode="json")
    for key in (
        "active_task_type",
        "active_task_spec",
        "active_task_extracted",
        "active_task_max_results",
        "active_task_pending_clarification",
        "active_task_clarification_question",
    ):
        updated.pop(key, None)
    return updated
