"""Route every task through the current bounded multi-agent execution chain."""

from __future__ import annotations

import logging
import os
import re
from copy import copy, deepcopy
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextvars import Context, ContextVar
from datetime import datetime, timezone
from hashlib import sha256
from uuid import uuid4
from dataclasses import replace as dataclass_replace
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import perf_counter
from typing import Any

from pydantic import ValidationError

from styleforge.workflow.execution_trace import execution_trace
from styleforge.agentic.context.grounding import (
    GroundingResolver,
)
from styleforge.agentic.context.memory_context import PreferenceRetriever
from styleforge.agentic.context.prompt_security import scan_prompt_injection
from styleforge.agentic.modify_comparison import (
    evidence_shortlist, rank_replacements, replacement_evidence_note,
)
from styleforge.agentic.intent_constraints import (
    explicit_modify_target_slots,
    missing_required_slots,
)
from styleforge.agentic.environment import (
    Draft,
    Environment,
    build_facts,
    resolve_active_outfit,
)
from styleforge.agentic.harness import StyleForgeHarness
from styleforge.agentic.batch_recommendation import cycling_meal_gap, outdoor_needs
from styleforge.agentic.master_orchestrator import compile_master_plan
from styleforge.agentic.task_spec import TaskSpec as AgentTaskSpec
from styleforge.agentic.tools.local_tools import (
    CAP_KNOWLEDGE,
    CAP_SKILLS,
    CAP_WEATHER,
    CAP_WEB_SEARCH,
)
from styleforge.context.builder import ContextPackBuilder
from styleforge.common.errors import ErrorCode
from styleforge.common.observability import observability, observability_context
from styleforge.core.categories import infer_slot
from styleforge.core.schemas import OutfitCandidate, RecommendationResult, TaskSpec
from styleforge.knowledge.retriever import KnowledgeRetriever
from styleforge.llm.client import LlmUnavailable, llm_request_deadline
from styleforge.models.agentic_contract import OutfitSnapshot
from styleforge.models.context import ContextPack
from styleforge.models.task import CandidateItem, TaskExecutionInput
from styleforge.models.task_session import TaskPhase, task_session_from_context
from styleforge.models.task_results import validate_task_result
from styleforge.orchestration.supervisor import MasterIntent, worker_route, resume_state, turn_context
from styleforge.llm.turn_budget import TurnBudget, budget
from styleforge.workflow.master_turn import execute_plan
from styleforge.common.resilience import Breakers, active, classify, run_agent
from styleforge.orchestration.task_router import TaskRoute, TaskType
from styleforge.orchestration.semantic_router import LlmTaskRouter, SemanticRouteOutcome
from styleforge.orchestration.semantic_constraints import (
    item_satisfies_constraints,
    normalize_evidence,
    product_verification_issues,
    resolve_inventory_constraints, semantic_constraint_issues,
    slot_choice_issues,
)
from styleforge.repositories.database import database_session, initialize_database
from styleforge.repositories.run_repository import finish_run, save_candidates, start_run
from styleforge.repositories.srcc_repository import PostgresSRCCStore
from styleforge.repositories.task_run_repository import (
    fail_task_run,
    finish_task_run,
    start_task_run,
)
from styleforge.repositories.user_preferences_repository import get_environment_profile
from styleforge.repositories.wardrobe_repository import list_items
from styleforge.services.memory_aggregator import apply_evidence
from styleforge.services.item_evidence import feature_sources
from styleforge.services.candidate_scoring import (
    calibrate_context_score,
    calibrate_professional_score,
    score_harness_candidate,
)
from styleforge.services.delivery_policy import (
    classify_outfit_delivery,
)
from styleforge.services.dialogue_policy import (
    explicit_outfit_count as _explicit_outfit_count,
    is_active_task_continuation,
    is_clarification_answer,
    is_contextual_task_resume,
    is_explicit_task_resume,
    is_locked_outfit_slot_adjustment,
    is_regenerate_outfit_request,
    is_targeted_outfit_modification,
    reset_outfit_bindings,
    targets_all_current_candidates as _targets_all_current_candidates,
)
from styleforge.services.memory_evidence import extract_language_evidence
from styleforge.services.outfit_delivery import (
    annotate_outfit_color_conflicts,
    finalize_batch_reasons,
    finalize_task_result,
    new_outfit_id,
    new_revision_outfit_id,
)
from styleforge.services.recommend_result_contract import (
    normalize_outfit_recommend_result,
)
from styleforge.services.requirement_evidence import select_product_evidence_candidates
from styleforge.tools.extension_analysis import analyze_extension_task


logger = logging.getLogger(__name__)
_SEMANTIC_ROUTING_CALLS: ContextVar[int] = ContextVar("styleforge_semantic_routing_calls", default=0)

_MEMORY_SLOTS = BoundedSemaphore(32)
_MEMORY_EXECUTOR = ThreadPoolExecutor(
    max_workers=2,
    thread_name_prefix="styleforge-memory",
)

# H3a-2 Memory scope gate: turn-scoped requests never feed long-term memory.
# EvidenceScope only distinguishes global/contextual (no turn type), so the gate
# is a deterministic request-level check. "这次想穿黑一点" is a current-session
# preference — ThreadPreferenceView already holds it; promoting it to the user
# profile would be wrong (Turn/Thread ≠ User Profile). Conservative by design:
# 宁可漏报、不误升级.
_TURN_SCOPE_RE = re.compile(r"(这次|刚才|今天|今晚|本场|本次|眼下|现在要)")


def _scope_gate(request: str) -> bool:
    """Whether a request is turn-scoped and must skip the long-term extractor."""
    return bool(_TURN_SCOPE_RE.search(request or ""))


_FOLLOW_UP_ADJUST_WORDS = (
    "更",
    "再",
    "别",
    "不",
    "一点",
    "太",
    "有点",
    "调整",
    "改变",
    "换成",
    "换",
    "改",
    "替换",
    "色系",
    "风格",
    "正式",
    "休闲",
    "简约",
    "商务",
    "酷",
    "花",
)
_EXPLICIT_REVERT_RE = re.compile(
    r"换回|改回|恢复成|恢复到|用回|穿回|还是(?:用|穿)(?:原来|之前|上一件|那件|旧的)"
)


def _explicit_revert_request(request: str) -> bool:
    """Only an explicit user instruction may restore a previously removed item."""
    text = re.sub(r"\s+", "", request or "")
    return any(
        not re.search(r"(?:别|不|不要|不用|不想|禁止|不能)(?:再|给我|把它)?$", text[:match.start()])
        for match in _EXPLICIT_REVERT_RE.finditer(text)
    )


def _catalog_text(item: Any) -> str:
    return normalize_evidence(" ".join([
        str(getattr(item, "name", "") or ""),
        str(getattr(item, "description", "") or ""),
        str(getattr(item, "color", "") or ""),
        *[str(value) for value in getattr(item, "features", None) or []],
    ]))


def _base_fit_goal_support(
    wardrobe_items: list[Any],
    item_ids: list[str],
    goals: list[Any],
) -> dict[str, Any]:
    """Check whether the current outfit already satisfies routed fit goals.

    Product claims require the existing deterministic catalog validator.  The
    visible lane only accepts explicit catalog words for the small set of
    appearance properties needed by follow-up modification; it never infers a
    hidden material or performance property from an image.
    """
    current = [item for item in wardrobe_items if item.item_id in set(item_ids)]
    rows: list[dict[str, Any]] = []
    for raw_goal in goals or []:
        goal = dict(raw_goal) if isinstance(raw_goal, dict) else {}
        if str(goal.get("priority") or "required") != "required":
            continue
        source = str(goal.get("source_text") or goal.get("goal") or "本轮要求")
        slot = str(goal.get("slot") or "outfit")
        relevant = (
            current
            if slot == "outfit"
            else [item for item in current if infer_slot(item.item_type) == slot]
        )
        basis = str(goal.get("evidence_basis") or "visible_assessment")
        supported = False
        evidence = ""
        evidence_items = relevant
        if basis == "product_verification":
            supported = not product_verification_issues(current, [goal])
        else:
            request_text = normalize_evidence(
                f"{source} {goal.get('goal', '')}"
            )
            text = " ".join(_catalog_text(item) for item in relevant)
            if any(marker in request_text for marker in ("久站", "长时间站立", "站很久")):
                basis = "product_verification"
                slot = "footwear"
                product_goal = {
                    **goal,
                    "slot": "footwear",
                    "capability": "comfort",
                    "evidence_basis": "product_verification",
                    "verification_terms": [
                        "comfort", "cushion", "support", "padded",
                        "insole", "久站", "舒适", "缓震",
                    ],
                }
                supported = not product_verification_issues(current, [product_goal])
                evidence_items = [
                    item for item in current
                    if infer_slot(item.item_type) == "footwear"
                ]
            elif any(marker in request_text for marker in ("保暖", "降温", "别搭得太薄", "不过薄")):
                supported = any(
                    marker in text
                    for marker in ("warm", "thermal", "insulated", "保暖", "羊毛", "针织")
                )
            elif any(marker in request_text for marker in ("柔和", "柔软", "不硬", "硬挺")):
                supported = any(
                    marker in text
                    for marker in ("soft", "柔软", "柔和", "knit", "knitted", "针织", "开衫")
                )
            elif any(marker in request_text for marker in ("轻盈", "轻一点", "轻薄", "不显沉重", "不想身上看着太重")):
                supported = any(
                    marker in text
                    for marker in (
                        "lightweight", "airy", "轻盈", "轻薄", "轻量",
                    )
                )
        if supported and evidence_items:
            evidence = "、".join(str(item.name) for item in evidence_items[:2])
        rows.append({
            "source_text": source,
            "supported": supported,
            "evidence": evidence,
            "evidence_basis": basis,
            "_slot": slot,
        })
    merged_rows: list[dict[str, Any]] = []
    row_indexes: dict[tuple[str, str, str], int] = {}
    for row in rows:
        source_key = normalize_evidence(str(row.get("source_text") or ""))
        if any(marker in source_key for marker in ("久站", "长时间站立", "站很久")):
            key = "family:standing"
        elif any(marker in source_key for marker in ("轻一点", "轻便", "轻薄", "轻盈", "显重", "看着太重")):
            key = "family:lightweight"
        elif any(marker in source_key for marker in ("柔和", "柔软", "硬挺", "太硬")):
            key = "family:softness"
        elif any(marker in source_key for marker in ("保暖", "降温", "太薄", "不过薄")):
            key = "family:warmth"
        else:
            key = source_key
        row["_family"] = key
        lane = (key, row["_slot"], row["evidence_basis"])
        index = row_indexes.get(lane)
        if index is None:
            row_indexes[lane] = len(merged_rows)
            merged_rows.append(dict(row))
            continue
        existing = merged_rows[index]
        if not row["supported"]:
            existing.update(supported=False, evidence="")
    specific = {r["_family"] for r in merged_rows if r["_slot"] != "outfit"}
    merged_rows = [r for r in merged_rows if not (
        r["_slot"] == "outfit" and r["_family"] in specific
        and r["evidence_basis"] == "visible_assessment"
    )]
    has_unresolved_product = any(
        not row["supported"] and row["evidence_basis"] == "product_verification"
        for row in merged_rows
    )
    for row in merged_rows:
        row.pop("_family", None)
        row.pop("_slot", None)
    return {
        "all_supported": bool(merged_rows) and all(
            row["supported"] for row in merged_rows
        ),
        "has_unresolved_product": has_unresolved_product,
        "rows": merged_rows,
    }


_FRESH_SCENARIO_WORDS = (
    "推荐",
    "面试",
    "聚会",
    "约会",
    "通勤",
    "上班",
    "旅行",
    "婚礼",
    "出席",
    "晚宴",
    "周末",
    "今天",
    "明天",
    "穿什么",
    "搭配",
    "选一套",
)

# The four extension task types run through Extension plus its closing node;
# they have no outfit chain and require an LLM client.
_EXTENSION_TYPES = frozenset(
    {
        TaskType.STYLE_ADVICE,
        TaskType.ITEM_ADVICE,
        TaskType.WARDROBE_COMPATIBILITY,
        TaskType.WARDROBE_GAP,
    }
)


def _complete_outfit_slots(
    item_ids: list[str],
    item_type_by_id: dict[str, str],
) -> bool:
    """Require shoes plus either separates or a one-piece garment."""
    if (any(not isinstance(uid, str) or uid not in item_type_by_id for uid in item_ids)
            or len(item_ids) != len(set(item_ids))):
        return False
    slots = {
        infer_slot(item_type_by_id.get(str(item_id), ""))
        for item_id in item_ids
    }
    return "footwear" in slots and (
        "one_piece" in slots or {"top", "bottom"} <= slots
    )


def _delivery_snapshot(candidate, item_ids, item_type_by_id):
    """Normalize persisted snapshots and check every supplied identity against the wardrobe."""
    raw = candidate.get("outfit")
    if raw is None:
        return None
    snapshot = OutfitSnapshot.model_validate(raw)
    expected = set(item_ids)
    if snapshot.item_ids and (len(snapshot.item_ids) != len(expected) or set(snapshot.item_ids) != expected):
        raise ValueError("Snapshot IDs differ from selected IDs")
    if snapshot.items and (
        len(snapshot.items) != len(expected)
        or {item.item_id for item in snapshot.items} != expected
        or any(infer_slot(item.item_type) != infer_slot(item_type_by_id[item.item_id])
               for item in snapshot.items)
    ):
        raise ValueError("Wardrobe and snapshot disagree")
    return snapshot


def _candidate_hard_valid(candidate):
    assessment = candidate.get("_review_assessment") or {}
    return (candidate.get("environment_valid") is True
            and isinstance(assessment, dict)
            and assessment.get("constraint_status") != "violated"
            and assessment.get("protocol_status") != "invalid")


def _wardrobe_can_form_complete_outfit(
    item_type_by_id: dict[str, str],
) -> bool:
    return _complete_outfit_slots(list(item_type_by_id), item_type_by_id)


def is_follow_up(request: str) -> bool:
    """Whether a short request is a follow-up adjustment to the current outfit.

    A follow-up must be short, express an adjustment direction, and contain no
    fresh-brief scenario markers (e.g. ``更正式一点`` yes, ``明天穿什么`` no).
    """
    text = re.sub(r"\s+", " ", request.strip().lower())
    if not text or len(text) > 20:
        return False
    if not any(word in text for word in _FOLLOW_UP_ADJUST_WORDS):
        return False
    if any(word in text for word in _FRESH_SCENARIO_WORDS):
        return False
    return True


def _merge_unique_rows(previous: Any, current: Any) -> list[Any]:
    """Merge JSON-safe semantic rows while preserving the original order."""
    merged: list[Any] = []
    seen: set[str] = set()
    for row in [*(previous or []), *(current or [])]:
        key = repr(row)
        if key in seen:
            continue
        seen.add(key)
        merged.append(deepcopy(row))
    return merged


def _dedupe_fit_goals(rows: Any) -> list[Any]:
    """Collapse the same grounded goal while retaining the stricter evidence contract."""
    merged: list[Any] = []
    indexes: dict[tuple[str, str, str], int] = {}
    evidence_rank = {"visible_assessment": 1, "product_verification": 2}
    for raw_row in rows or []:
        row = deepcopy(raw_row)
        if not isinstance(row, dict):
            merged.append(row)
            continue
        key = (
            str(row.get("slot") or "").strip().casefold(),
            re.sub(r"\s+", "", str(row.get("source_text") or "")).casefold(),
            str(row.get("capability") or "").strip().casefold(),
        )
        if not all(key[:2]):
            merged.append(row)
            continue
        existing_index = indexes.get(key)
        if existing_index is None:
            indexes[key] = len(merged)
            merged.append(row)
            continue
        existing = merged[existing_index]
        if not isinstance(existing, dict):
            continue
        existing_rank = evidence_rank.get(str(existing.get("evidence_basis") or ""), 0)
        current_rank = evidence_rank.get(str(row.get("evidence_basis") or ""), 0)
        if current_rank > existing_rank:
            merged[existing_index] = row
    return merged


def _semantic_row_slot(row: Any) -> str:
    if not isinstance(row, dict):
        return ""
    return str(row.get("slot") or row.get("target_slot") or "").strip()


def _constraint_supersession_slots(request: str, current: dict[str, Any]) -> set[str]:
    """Return slots whose earlier requirements are explicitly replaced now."""
    compact = re.sub(r"\s+", "", request.strip().casefold())
    if not re.search(
        r"(?:算了|改成|换成|改为|换一下|换掉|更换|还是按|就按|"
        r"按[^，。！？]{0,16}要求|别用|不要|下次再|看腻了|放弃)",
        compact,
    ):
        return set()
    slots = {
        _semantic_row_slot(row)
        for field in ("item_constraints", "fit_goals")
        for row in current.get(field) or []
        if _semantic_row_slot(row)
    }
    target = str(current.get("target_slot") or "").strip()
    if target:
        slots.add(target)
    return slots


def _resume_route(
    route: TaskRoute,
    session_context: dict[str, Any] | None,
    request: str,
) -> TaskRoute:
    """Restore the frozen task brief and apply only grounded current-turn additions."""
    context = session_context or {}
    task_state = task_session_from_context(context)
    previous_spec = task_state.task_spec if task_state else None
    previous_extracted = task_state.extracted if task_state else None
    if not isinstance(previous_spec, dict) or not isinstance(previous_extracted, dict):
        return route
    if str(previous_spec.get("task_type") or "") != route.task_type.value:
        return route
    # A seed that only establishes task ownership is not prior user context.
    if not str(previous_spec.get("request") or "").strip() and not previous_extracted:
        return route

    current = route.extracted
    merged = deepcopy(previous_extracted)
    pending_clarification = bool(task_state and task_state.phase is TaskPhase.NEED_USER)
    explicit_resume = is_explicit_task_resume(request)
    current_conflict_codes = {
        str(row.get("code") or "")
        for row in current.get("semantic_metadata_warnings") or []
        if isinstance(row, dict)
    }
    has_new_deterministic_conflict = bool(current_conflict_codes.intersection({
        "complete_outfit_without_footwear_conflict",
        "global_preserve_replace_conflict",
        "anchor_exclusion_conflict",
        "unspecified_style_element_rejection",
        "wardrobe_gap_without_inventory_conflict",
        "compatibility_without_inventory_conflict",
        "explicit_footwear_authority_conflict",
    }))
    # These fields describe a question already answered by this turn. A bare
    # "continue editing the previous outfit" is also an explicit request to
    # resume, not a fresh reason to block on the router's clarification.
    if pending_clarification or explicit_resume:
        merged.pop("needs_clarification", None)
        merged.pop("clarification_question", None)
    list_fields = (
        "scenarios", "required_slots", "preserve_slots", "slot_choices",
        "item_constraints", "fit_goals", "semantic_metadata_warnings",
    )
    superseded_slots = _constraint_supersession_slots(request, current)
    if superseded_slots:
        for field in ("item_constraints", "fit_goals"):
            merged[field] = [
                deepcopy(row)
                for row in merged.get(field) or []
                if _semantic_row_slot(row) not in superseded_slots
            ]
    for field in list_fields:
        if current.get(field):
            merged[field] = _merge_unique_rows(merged.get(field), current.get(field))
    # Same-slot reversals replace the prior requirement rather than appending
    # to it (for example "白球鞋下次再穿" after "想穿白球鞋").
    if superseded_slots:
        for field in ("item_constraints", "fit_goals"):
            current_rows = [
                deepcopy(row) for row in current.get(field) or []
                if _semantic_row_slot(row) in superseded_slots
            ]
            retained = [
                deepcopy(row) for row in merged.get(field) or []
                if _semantic_row_slot(row) not in superseded_slots
            ]
            merged[field] = _merge_unique_rows(retained, current_rows)
    merged["fit_goals"] = _dedupe_fit_goals(merged.get("fit_goals"))
    for field in (
        "target_slot", "retrieval_query", "item_reference",
        "needs_clarification", "clarification_question",
    ):
        if (pending_clarification or explicit_resume) and field in {
            "needs_clarification", "clarification_question",
        } and not has_new_deterministic_conflict:
            continue
        if current.get(field):
            merged[field] = deepcopy(current[field])

    previous_request = str(previous_spec.get("request") or "").strip()
    has_delta = any(current.get(field) for field in list_fields[:-1]) or any(
        current.get(field) for field in ("target_slot", "item_reference")
    )
    semantic_request = (
        f"{previous_request}\n本轮补充：{request}"
        if (has_delta or pending_clarification) and request not in previous_request
        else previous_request or request
    )
    previous_goal = str(previous_spec.get("goal") or semantic_request)
    merged["task_spec"] = AgentTaskSpec.from_semantics(
        semantic_request,
        route.task_type.value,
        previous_goal,
        merged,
    ).model_dump(mode="json")
    merged.setdefault("semantic_metadata_warnings", []).append({
        "code": "session_task_spec_restored",
        "field": "task_spec",
        "count": 1,
    })
    return dataclass_replace(route, extracted=merged)


def _resolve_anchor_confirmation(task, state, route, wardrobe) -> None:
    from styleforge.core.garment_attributes import SUBTYPE_RULES, item_matches_subtype
    from styleforge.tools.extension_items import COLOR_ALIASES

    if route.task_type != TaskType.ITEM_ADVICE or not state or state.pending_field != 'anchor_description_conflict':
        return
    selected = task.item_id or task.selected_item_id
    if not selected or selected not in state.anchor_item_ids:
        return
    if not re.fullmatch(r'(?:就|还是)?(?:保留这[件双条个]|这[件双条个](?:别换掉?|不要换|不换)|用这[件双条个])(?:就行|吧|了)?[。！! ]*', task.request.strip()):
        return
    item = next((i for i in wardrobe if i.item_id == selected), None)
    if item is None:
        return
    colors = {alias for _, aliases in COLOR_ALIASES for alias in aliases}
    # Only remove a color qualifier if the selected garment independently
    # verifies the remainder. Never discard material, fit or performance terms.
    aliases = {alias for key, spec in SUBTYPE_RULES.items()
               if item_matches_subtype(item, key) for alias in spec.include}

    def color_description(term):
        term = term.strip().casefold()
        if term in colors:
            return True
        for color in sorted(colors, key=len, reverse=True):
            if term.startswith(color):
                noun = term[len(color):].strip()
                if noun in aliases or (noun.endswith("s") and noun[:-1] in aliases):
                    return True
        return False

    retained = []
    removed = []
    for rule in route.extracted.get('item_constraints') or []:
        terms = set(rule.get('include_any') or [])
        if (rule.get('slot') == infer_slot(item.item_type) and terms and all(map(color_description, terms))
                and not rule.get('exclude_any') and not item_satisfies_constraints(item, [rule])):
            removed.append(rule)
        else:
            retained.append(rule)
    if removed:
        disputed_tokens = {
            alias
            for rule in removed
            for term in rule.get("include_any") or []
            for alias in sorted(colors, key=len, reverse=True)
            if str(term).casefold().startswith(alias)
        }

        def remove_tokens(text: str) -> str:
            cleaned = str(text or "")
            for token in sorted(disputed_tokens, key=len, reverse=True):
                if re.fullmatch(r"[A-Za-z ]+", token):
                    cleaned = re.sub(rf"(?i)\b{re.escape(token)}\b", "", cleaned)
                else:
                    cleaned = cleaned.replace(token, "")
            return re.sub(r"[ \t]+", " ", cleaned).strip(" ，,。\n")

        removed_sources = {
            str(rule.get("source_text") or "").strip()
            for rule in removed
            if str(rule.get("source_text") or "").strip()
        }
        retained_goals = [
            goal for goal in route.extracted.get("fit_goals") or []
            if str((goal if isinstance(goal, dict) else goal.model_dump()).get("source_text") or "").strip()
            not in removed_sources
        ]
        previous_spec = dict(route.extracted.get("task_spec") or {})
        previous_request = remove_tokens(str(previous_spec.get("request") or ""))
        confirmation = f"确认保留已选单品「{item.name}」"
        semantic_request = "\n".join(
            part for part in (previous_request, confirmation) if part
        )
        previous_goal = remove_tokens(str(previous_spec.get("goal") or ""))
        semantic_goal = previous_goal or confirmation
        if item.name not in semantic_goal:
            semantic_goal += f"，以「{item.name}」为确认保留的锚点"
        route.extracted.update(
            item_constraints=retained,
            fit_goals=retained_goals,
            confirmed_anchor_id=selected,
            confirmed_anchor_name=item.name,
            superseded_anchor_constraints=removed,
        )
        route.extracted.pop('pending_field', None)
        spec = AgentTaskSpec.from_semantics(
            semantic_request,
            route.task_type.value,
            semantic_goal,
            route.extracted,
        ).model_dump(mode="json")
        requirements = list(dict.fromkeys([
            *(
                remove_tokens(str(value))
                for value in previous_spec.get("requirements") or []
                if remove_tokens(str(value))
            ),
            *(
                str(value).strip()
                for value in spec.get("requirements") or []
                if str(value).strip() and str(value) != "保留已确认的锚点单品"
            ),
            f"保留已确认的锚点单品：{item.name}（{selected}）",
        ]))
        spec.update(
            request=semantic_request,
            goal=semantic_goal,
            requirements=requirements,
            confirmed_anchor_id=selected,
            item_constraints=retained,
            fit_goals=retained_goals,
        )
        route.extracted["task_spec"] = spec


def _replaces_item_anchor(request: str) -> bool:
    compact = re.sub(r"\s+", "", request.strip().casefold())
    return bool(re.search(
        r"(?:别用这(?:件|双|条|个)|不要这(?:件|双|条|个)|换(?:一|两)?(?:件|双|条|个)|"
        r"换成|改用|不用原来|别围绕原来)",
        compact,
    ))


def _restore_task_input_from_state(
    task_input: TaskExecutionInput,
    task_state: Any,
) -> TaskExecutionInput:
    """Hydrate omitted follow-up anchors from the authoritative task state."""
    if task_state is None:
        return task_input
    if is_regenerate_outfit_request(task_input.request):
        return task_input
    active_type = str(task_state.task_type or "")
    targeted_modification = bool(
        task_state.current_outfit_id
        and is_targeted_outfit_modification(task_input.request)
    )
    continuation = bool(
        task_state.owns_next_turn
        or is_explicit_task_resume(task_input.request)
        or is_contextual_task_resume(task_input.request)
        or is_active_task_continuation(
            task_input.request,
            active_type,
            has_session_outfit=bool(task_state.current_item_ids),
        )
    )
    if not continuation and not targeted_modification:
        return task_input
    updates: dict[str, Any] = {}
    if (
        active_type == TaskType.ITEM_ADVICE.value
        and not task_input.item_id
        and not task_input.selected_item_id
        and task_state.anchor_item_ids
        and not _replaces_item_anchor(task_input.request)
    ):
        updates["item_id"] = task_state.anchor_item_ids[0]
        updates["selected_item_id"] = task_state.anchor_item_ids[0]
    if active_type == TaskType.OUTFIT_MODIFY.value or targeted_modification:
        targets_all = (
            len(task_state.current_candidates) > 1
            and _targets_all_current_candidates(task_input.request)
        )
        if not targets_all and not task_input.current_outfit_id and task_state.current_outfit_id:
            updates["current_outfit_id"] = task_state.current_outfit_id
        if not targets_all and not task_input.current_item_ids and task_state.current_item_ids:
            updates["current_item_ids"] = list(task_state.current_item_ids)
    if (
        active_type == TaskType.WARDROBE_COMPATIBILITY.value
        and task_input.candidate_item is None
        and task_state.candidate_item
    ):
        updates["candidate_item"] = CandidateItem.model_validate(task_state.candidate_item)
    return task_input.model_copy(update=updates) if updates else task_input


# Body regions the Agent writes in placement -> the slot word the front end
# shows (``target_slot``). Best-effort mapping only; empty when unknown.
_REGION_TO_SLOT = {
    "upper_body": "top",
    "lower_body": "bottom",
    "feet": "footwear",
    "full_body": "dress",
    "accessory": "accessory",
}


def _semantic_intent_payload(outcome: Any) -> dict[str, Any] | None:
    """Return the first Agent-owned semantic intent in a JSON-safe shape."""
    entries = outcome if isinstance(outcome, list) else [outcome]
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        intent = entry.get("user_intent")
        if intent is None:
            continue
        if hasattr(intent, "model_dump"):
            return intent.model_dump(mode="json")
        if isinstance(intent, dict):
            return dict(intent)
    return None


def _semantic_route_usage(diagnostics: dict[str, Any]) -> dict[str, Any]:
    """Use the same counters for successful and failed semantic calls."""
    return {
        "logical_calls": 1,
        "provider_attempts": int(diagnostics.get("provider_attempts") or 0),
        "provider_retries": int(diagnostics.get("retries") or 0),
        "latency_ms": int(diagnostics.get("latency_ms") or 0),
        "prompt_tokens": int(diagnostics.get("prompt_tokens") or 0),
        "completion_tokens": int(diagnostics.get("completion_tokens") or 0),
        "total_tokens": int(diagnostics.get("prompt_tokens") or 0)
        + int(diagnostics.get("completion_tokens") or 0),
        "by_agent": {"semantic_router": 1}, "by_method": {"chat_json": 1},
        "latency_ms_by_agent": {"semantic_router": int(diagnostics.get("latency_ms") or 0)},
    }


def _merge_llm_usage(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine independent harness usage without hiding provider retries."""
    merged: dict[str, Any] = {
        "logical_calls": 0,
        "provider_attempts": 0,
        "provider_retries": 0,
        "latency_ms": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "by_agent": {},
        "by_method": {},
        "latency_ms_by_agent": {},
        "call_timings": [],
        "provider_diagnostics_complete": all(entry.get("provider_diagnostics_complete", True) for entry in entries),
    }
    for entry in entries:
        for key in (
            "logical_calls",
            "provider_attempts",
            "provider_retries",
            "latency_ms",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
        ):
            merged[key] += int(entry.get(key, 0) or 0)
        for group in ("by_agent", "by_method"):
            for name, count in (entry.get(group) or {}).items():
                merged[group][name] = merged[group].get(name, 0) + int(count or 0)
        for name, duration in (entry.get("latency_ms_by_agent") or {}).items():
            merged["latency_ms_by_agent"][name] = round(merged["latency_ms_by_agent"].get(name, 0) + float(duration or 0), 2)
        merged["call_timings"].extend(entry.get("call_timings") or [])
    merged["by_agent"] = dict(sorted(merged["by_agent"].items()))
    merged["by_method"] = dict(sorted(merged["by_method"].items()))
    return merged


def _merge_tool_usage(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine native harness tool usage across one or more target runs."""
    merged: dict[str, Any] = {
        "calls": 0,
        "successful_calls": 0,
        "failed_calls": 0,
        "by_tool": {},
        "trace": [],
    }
    for entry in entries:
        for key in ("calls", "successful_calls", "failed_calls"):
            merged[key] += int(entry.get(key, 0) or 0)
        for name, count in (entry.get("by_tool") or {}).items():
            merged["by_tool"][name] = merged["by_tool"].get(name, 0) + int(
                count or 0
            )
        for row in entry.get("trace") or []:
            if isinstance(row, dict):
                merged["trace"].append({
                    **row,
                    "sequence": len(merged["trace"]) + 1,
                })
    merged["by_tool"] = dict(sorted(merged["by_tool"].items()))
    return merged


def _merge_protocol_usage(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine Agent protocol failures across one or more target runs."""
    merged: dict[str, Any] = {
        "errors": 0,
        "retryable_errors": 0,
        "by_agent": {},
        "by_code": {},
        "examples": [],
    }
    for entry in entries:
        for key in ("errors", "retryable_errors"):
            merged[key] += int(entry.get(key, 0) or 0)
        for group in ("by_agent", "by_code"):
            for name, count in (entry.get(group) or {}).items():
                merged[group][name] = merged[group].get(name, 0) + int(count or 0)
        for example in entry.get("examples") or []:
            if isinstance(example, dict) and len(merged["examples"]) < 5:
                merged["examples"].append(dict(example))
    for group in ("by_agent", "by_code"):
        merged[group] = dict(sorted(merged[group].items()))
    return merged


class MultiTaskWorkflow:
    """Router + the Multi-Agent Harness primary chains for all six task types."""

    def __init__(
        self,
        *,
        database_path: str,
        knowledge_root: Path,
        llm_client: Any | None,
        chroma_store: Any | None = None,
        text_embedder: Any | None = None,
        wardrobe_retriever: Any | None = None,
        # Web search for the agentic ``search_web`` tool. None degrades the
        # tool to an "unconfigured" observation; the loop keeps working.
        web_search_provider: Any | None = None,
        # Agentic recommend extras: ``get_weather`` provider + Task Skill root
        # (``knowledge/skills``). None degrades each tool to "unconfigured".
        weather_provider: Any | None = None,
        skills_root: Path | None = None,
        # H3a-3 grounding: global default city (e.g. settings.weather_default_location)
        # + injectable clock for deterministic tests.
        default_location: str = "",
        today_provider: Any | None = None,
        defer_memory_extraction: bool = False,
        semantic_router: LlmTaskRouter | None = None,
        vision_client: Any | None = None,
        image_root: Path | None = None,
        artifact_root: Path | None = None,
        agent_model_call_limit: int = 9,
        agent_time_budget_seconds: float = 45.0,
        agent_model_call_timeout_seconds: float = 15.0,
        state_aware_context: bool = False,
    ) -> None:
        self.database_path = database_path
        self.knowledge_root = knowledge_root.resolve()
        self.llm_client = llm_client
        self.agent_breakers = Breakers()
        self.wardrobe_retriever = wardrobe_retriever
        self.web_search_provider = web_search_provider
        self.weather_provider = weather_provider
        self.skills_root = skills_root
        self.defer_memory_extraction = defer_memory_extraction
        self.semantic_router = semantic_router
        self.vision_client = vision_client
        self.image_root = image_root
        self.artifact_root = (artifact_root or self.knowledge_root.parent).resolve()
        self.agent_model_call_limit = max(1, int(agent_model_call_limit))
        self.agent_time_budget_seconds = max(0.1, float(agent_time_budget_seconds))
        self.agent_model_call_timeout_seconds = max(
            0.1,
            float(agent_model_call_timeout_seconds),
        )
        self.state_aware_context = bool(state_aware_context)
        self._memory_futures: set[Future[Any]] = set()
        self._memory_futures_lock = Lock()
        self.context_builder = ContextPackBuilder(self.database_path)
        # Shared retriever; vector retrieval is additive and degrades to
        # keyword-only when Chroma/model loading fails.
        self.knowledge_retriever = KnowledgeRetriever(
            self.knowledge_root,
            chroma_store=chroma_store,
            text_embedder=text_embedder,
        )
        initialize_database(self.database_path)
        # H3a-3: deterministic Search-before-Ask resolver. ``today_provider`` is
        # injectable so tests freeze "today"; the resolver derives the current
        # city from device → profile → global default.
        self.grounding_resolver = GroundingResolver(
            default_location=default_location,
            today_provider=today_provider,
        )
        # H3a-4: layered long-term preference recall (read-chain tail). Shared
        # by recommend and modify; the Thread layer stays in thread_context.
        self.memory_retriever = PreferenceRetriever()

    def _route_with_session_and_usage(
        self,
        task_input: TaskExecutionInput,
        session_context: dict[str, Any] | None,
    ) -> tuple[TaskRoute, dict[str, Any]]:
        """Route with the production LLM router."""
        task_state = task_session_from_context(session_context)
        session_outfit_id = (
            task_state.current_outfit_id if task_state
            else (session_context or {}).get("current_outfit_id") or ""
        )
        session_item_ids = (
            list(task_state.current_item_ids) if task_state
            else list((session_context or {}).get("current_item_ids") or [])
        )
        active_task_type = task_state.task_type if task_state else ""
        pending_clarification = bool(task_state and task_state.owns_next_turn)
        regenerate = is_regenerate_outfit_request(task_input.request)
        targeted_outfit_edit = bool(
            not regenerate
            and is_targeted_outfit_modification(task_input.request)
            and (
                session_outfit_id
                or task_input.current_outfit_id
                or task_input.current_item_ids
            )
        )
        resume_signal = False if regenerate else (
            is_explicit_task_resume(task_input.request) or (
                pending_clarification and is_clarification_answer(task_input.request)
            ) or (
                bool(task_state) and (
                    is_contextual_task_resume(task_input.request)
                    or is_active_task_continuation(
                        task_input.request,
                        active_task_type,
                        has_session_outfit=bool(session_item_ids),
                    )
                )
            )
        )
        resume_task_type: TaskType | None = None
        requested_value = getattr(
            task_input.requested_task_type, "value", task_input.requested_task_type
        )
        requested_matches_active = bool(
            task_input.requested_task_type is None
            or str(requested_value) == active_task_type
        )
        if (
            requested_matches_active
            and active_task_type
            and resume_signal
        ):
            try:
                resume_task_type = TaskType(str(active_task_type))
            except ValueError:
                resume_task_type = None
        if regenerate:
            requested_for_router = TaskType.OUTFIT_RECOMMEND
            if (task_state is not None and active_task_type == TaskType.OUTFIT_RECOMMEND.value
                    and task_state.task_spec):
                resume_task_type = TaskType.OUTFIT_RECOMMEND
        elif targeted_outfit_edit:
            requested_for_router = TaskType.OUTFIT_MODIFY
            resume_task_type = None
        else:
            requested_for_router = task_input.requested_task_type or resume_task_type
        semantic_router = getattr(self, "semantic_router", None)
        if semantic_router is not None:
            locked_slot_adjustment = bool(
                task_input.requested_task_type is None
                and resume_task_type is None
                and (task_input.current_outfit_id or task_input.current_item_ids)
                and is_locked_outfit_slot_adjustment(task_input.request)
            )
            requested_for_router = (
                requested_for_router
                or (TaskType.OUTFIT_MODIFY if locked_slot_adjustment else None)
            )
            try:
                with llm_request_deadline(self.agent_model_call_timeout_seconds):
                    outcome: SemanticRouteOutcome = semantic_router.route(
                        task_input.request,
                        current_outfit_id=task_input.current_outfit_id,
                        has_current_items=bool(task_input.current_item_ids),
                        has_anchor_item=bool(task_input.item_id or task_input.selected_item_id),
                        has_candidate_item=task_input.candidate_item is not None,
                        has_session_outfit=bool(session_item_ids),
                        requested_task_type=requested_for_router,
                        prior_task_request=(
                            str((task_state.task_spec or {}).get("request") or "")
                            if resume_task_type is not None and task_state is not None
                            else ""
                        ),
                        max_calls=getattr(self, "agent_model_call_limit", 9),
                    )
            except Exception as error:
                diagnostics = getattr(error, "diagnostics", None)
                if not isinstance(getattr(error, "llm_usage", None), dict) and diagnostics is not None and hasattr(diagnostics, "to_dict"):
                    error.llm_usage = _semantic_route_usage(diagnostics.to_dict())
                raise
            diagnostics = outcome.diagnostics.to_dict()
            route = outcome.route
            if resume_task_type is not None:
                route = _resume_route(route, session_context, task_input.request)
                route = dataclass_replace(
                    route,
                    confidence=1.0,
                    reason="hybrid_route:session_task_resume",
                )
            elif locked_slot_adjustment:
                route = dataclass_replace(
                    route,
                    confidence=1.0,
                    reason="hybrid_route:locked_outfit_slot_adjustment",
                )
            return route, outcome.llm_usage or _semantic_route_usage(diagnostics)
        raise LlmUnavailable("semantic routing requires an LLM client")

    def _route_with_session(
        self,
        task_input: TaskExecutionInput,
        session_context: dict[str, Any] | None,
    ) -> TaskRoute:
        """Return the semantic route without its usage diagnostics."""
        return self._route_with_session_and_usage(task_input, session_context)[0]

    def _extract_memories(
        self, task_input: TaskExecutionInput, *, observed_at=None, origin_id=None,
    ) -> None:
        """Distill preference evidence via LLM and aggregate it; failures swallowed."""
        # A turn-scoped request stays in ThreadPreferenceView and never
        # promotes to the cross-session user profile.
        if _scope_gate(task_input.request):
            return
        try:
            evidence = extract_language_evidence(self.llm_client, task_input.request)
            if not evidence:
                return
            with database_session(self.database_path) as connection:
                apply_evidence(
                    connection, task_input.user_id, evidence,
                    observed_at=observed_at, origin_id=origin_id,
                )
        except Exception as error:
            # Memory extraction is best-effort and must never fail a task run.
            logger.warning(
                "memory_extraction_dropped user_id=%s error_type=%s",
                task_input.user_id,
                type(error).__name__,
            )

    def _process_memories(self, task_input: TaskExecutionInput) -> bool:
        """Run memory extraction inline for tests or schedule it for serving."""
        # A planner's paraphrase is not a statement by the user.
        if (turn_context.get() or {}).get("worker"):
            return False
        if _scope_gate(task_input.request) or self.llm_client is None:
            return False
        from styleforge.repositories.task_recovery import current_ticket

        ticket = current_ticket.get()
        origin = ticket.job_id if ticket else str(uuid4())
        digest = sha256(task_input.request.encode()).hexdigest()
        observed = datetime.now(timezone.utc).isoformat()

        def run_memory() -> None:
            timeout = min(30.0, getattr(self, "agent_model_call_timeout_seconds", 20.0))
            token = budget.set(TurnBudget(calls=2, tokens=24000, seconds=timeout))
            try:
                with llm_request_deadline(timeout):
                    self._extract_memories(
                        task_input, observed_at=observed, origin_id=f"language:{origin}:{digest}",
                    )
            finally:
                budget.reset(token)

        if not self.defer_memory_extraction:
            Context().run(run_memory)
            return False
        slots = _MEMORY_SLOTS
        if not slots.acquire(blocking=False):
            observability.record_operation(
                "memory_queue_full", success=False, degraded=True, component="memory"
            )
            return False
        try:
            future = _MEMORY_EXECUTOR.submit(Context().run, run_memory)
        except RuntimeError:
            slots.release()
            observability.record_operation(
                "memory_queue_closed", success=False, degraded=True, component="memory"
            )
            return False
        with self._memory_futures_lock:
            self._memory_futures.add(future)

        def discard(completed: Future[Any]) -> None:
            slots.release()
            with self._memory_futures_lock:
                self._memory_futures.discard(completed)

        future.add_done_callback(discard)
        return True

    def wait_for_background_tasks(self, timeout: float = 10.0) -> bool:
        """Test/maintenance hook: wait for this workflow's queued memory work."""
        with self._memory_futures_lock:
            pending = set(self._memory_futures)
        if not pending:
            return True
        _done, not_done = wait(pending, timeout=timeout)
        return not not_done

    @staticmethod
    def _usage_payload(
        foreground: dict[str, Any], *, memory_scheduled: bool
    ) -> dict[str, Any]:
        return {
            "foreground": foreground,
            "background": {
                "memory_extraction_scheduled": memory_scheduled,
                "logical_calls_expected": 1 if memory_scheduled else 0,
            },
            "known_logical_calls": int(foreground.get("logical_calls", 0))
            + (1 if memory_scheduled else 0),
        }

    def _record_task_failure(
        self,
        *,
        run_id: str,
        error: Exception,
        context_pack: dict[str, Any] | None,
    ) -> None:
        """Persist a failed run without ever masking the original exception."""
        if active.get() is not None and active.get().stop.is_set():
            return
        try:
            with database_session(self.database_path) as connection:
                fail_task_run(
                    connection,
                    run_id=run_id,
                    error=error,
                    context_pack=context_pack,
                )
        except Exception as journal_error:
            logger.exception(
                "task_failure_journal_failed run_id=%s root_error_type=%s journal_error_type=%s",
                run_id,
                type(error).__name__,
                type(journal_error).__name__,
            )

    def execute(
        self,
        task_input: TaskExecutionInput,
        *,
        session_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        workflow = self
        if not task_input.allow_external_tools:
            # The API caches this workflow. Never mutate providers shared by other requests.
            workflow = copy(self)
            workflow.web_search_provider = None
            workflow.weather_provider = None
        pool = TurnBudget()
        token = budget.set(pool)
        try:
            with llm_request_deadline(120):
                output = workflow._execute_scoped(task_input, session_context=session_context)
            if isinstance(output, dict) and output.get("run_id"):
                output["turn_budget"] = pool.snapshot()
            return output
        finally:
            budget.reset(token)

    def _execute_scoped(
        self,
        task_input: TaskExecutionInput,
        *,
        session_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        started_at = perf_counter()
        run_id = ""
        route_usage: dict[str, Any] = {}
        try:
            request_fingerprint = task_input.request_fingerprint()
            task_state = task_session_from_context(session_context)
            regenerate = is_regenerate_outfit_request(task_input.request)
            if regenerate:
                count = _explicit_outfit_count(task_input.request)
                if count is None and task_state and task_state.task_type == TaskType.OUTFIT_RECOMMEND.value:
                    count = task_state.max_results
                task_input = task_input.model_copy(update={
                    "requested_task_type": TaskType.OUTFIT_RECOMMEND,
                    "current_outfit_id": "",
                    "current_item_ids": [],
                    "item_id": "",
                    "selected_item_id": "",
                    **({"max_results": count} if count is not None else {}),
                })
                session_context = reset_outfit_bindings(session_context)
                task_state = task_session_from_context(session_context)
            else:
                task_input = _restore_task_input_from_state(task_input, task_state)
            pending_clarification = bool(task_state and task_state.owns_next_turn)
            if is_explicit_task_resume(task_input.request) or (
                pending_clarification and is_clarification_answer(task_input.request)
            ):
                explicit_count = _explicit_outfit_count(task_input.request)
                inherited_count = task_state.max_results if task_state else None
                resolved_count = explicit_count or (
                    int(inherited_count)
                    if isinstance(inherited_count, int) and 1 <= inherited_count <= 10
                    else None
                )
                if resolved_count is not None and resolved_count != task_input.max_results:
                    task_input = task_input.model_copy(update={"max_results": resolved_count})
            security_inputs = [("request", task_input.request)]
            if task_input.candidate_item is not None:
                security_inputs.extend(
                    (
                        ("candidate_name", task_input.candidate_item.name),
                        ("candidate_description", task_input.candidate_item.description),
                    )
                )
            security_categories = {
                category
                for source, value in security_inputs
                for category in scan_prompt_injection(
                    value, source=f"task_input:{source}"
                ).categories
            }
            if security_categories:
                observability.record_operation(
                    "prompt_security",
                    success=True,
                    degraded=True,
                    component="prompt_security",
                    source="task_input",
                    signal_count=len(security_categories),
                    categories=sorted(security_categories),
                )
            cached = worker_route.get()
            resume = resume_state.get()
            if cached is not None:
                route = cached
            elif resume and not (turn_context.get() or {}).get("worker"):
                route = TaskRoute(MasterIntent.MULTI, "master", 1.0, "resume", (), resume["plan"])
            else:
                route, route_usage = self._route_with_session_and_usage(task_input, session_context)
            with database_session(self.database_path) as connection:
                run_id = start_task_run(
                    connection,
                    user_id=task_input.user_id,
                    task_type=route.task_type,
                    request=task_input.request,
                    idempotency_key=task_input.idempotency_key,
                    request_fingerprint=request_fingerprint,
                )
            if active.get() is not None:
                active.get().run_id = run_id
            with observability_context(run_id=run_id):
                routing_token = _SEMANTIC_ROUTING_CALLS.set(int(route_usage.get("logical_calls") or 0))
                try:
                    def dispatch():
                        return self._execute_started_run(task_input, route, run_id, session_context)
                    if active.get() is not None or route.task_type == MasterIntent.MULTI:
                        result = dispatch()
                    else:
                        result = run_agent(self, route.task_type.value, dispatch, run_id)
                finally:
                    _SEMANTIC_ROUTING_CALLS.reset(routing_token)
                if (
                    route.task_type == MasterIntent.MULTI and result.get("status") == "completed"
                    and not (result.get("result") or {}).get("degraded")
                ):
                    scheduled = self._process_memories(task_input)
                    result["llm_usage"] = self._usage_payload(
                        (result.get("llm_usage") or {}).get("foreground") or {},
                        memory_scheduled=scheduled,
                    )
                if route_usage:
                    result["llm_call_count"] = int(result.get("llm_call_count", 0)) + int(route_usage.get("logical_calls") or 0)
                    existing_usage = result.get("llm_usage") or {}
                    foreground = existing_usage.get("foreground") or {}
                    existing_usage["foreground"] = _merge_llm_usage(
                        [route_usage, foreground]
                    )
                    background = existing_usage.get("background") or {
                        "memory_extraction_scheduled": False,
                        "logical_calls_expected": 0,
                    }
                    existing_usage["background"] = background
                    existing_usage["known_logical_calls"] = int(
                        existing_usage["foreground"].get("logical_calls", 0)
                    ) + int(background.get("logical_calls_expected", 0))
                    result["llm_usage"] = existing_usage
        except Exception as error:
            if route_usage:
                error.llm_usage = _merge_llm_usage([route_usage, getattr(error, "llm_usage", None) or {}])
            if "route" in locals():
                error.task_route = route.to_dict()
                self._record_task_failure(run_id=run_id, error=error, context_pack=None)
            code = (
                ErrorCode.LLM_UNAVAILABLE.value
                if isinstance(error, LlmUnavailable)
                else ErrorCode.AGENT_EXECUTION_FAILED.value
            )
            observability.record_operation(
                "task_run",
                success=False,
                duration_ms=(perf_counter() - started_at) * 1000.0,
                retryable=classify(error).retryable,
                error_code=code,
                component="task_workflow",
                run_id=run_id,
                task_type=(route.task_type.value if "route" in locals() else "unknown"),
                error_type=type(error).__name__,
            )
            raise
        observability.record_operation(
            "task_run",
            success=True,
            duration_ms=(perf_counter() - started_at) * 1000.0,
            component="task_workflow",
            run_id=run_id,
            task_type=route.task_type.value,
            status=str(result.get("status") or ""),
        )
        return result

    def _execute_started_run(
        self,
        task_input: TaskExecutionInput,
        route: TaskRoute,
        run_id: str,
        session_context: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if isinstance(route.task_type, MasterIntent):
            response = execute_plan(self, task_input, route, session_context, _semantic_route_usage, _merge_llm_usage)
            with database_session(self.database_path) as connection:
                finish_task_run(connection, run_id=run_id, status=response["status"],
                                context_pack={}, result=response["result"],
                                diagnostics={"master": route.to_dict()})
            return {**response, "run_id": run_id, "user_id": task_input.user_id,
                    "request": task_input.request, "task_type": route.task_type.value,
                    "context_pack": {}, "diagnostics": {}, "route": route.to_dict()}
        try:
            initial_context = self.context_builder.build(task_input, route)
        except Exception as error:
            self._record_task_failure(run_id=run_id, error=error, context_pack={})
            raise
        # Every task runs the current bounded multi-agent chain.
        if route.task_type is TaskType.OUTFIT_MODIFY:
            return self._run_agentic_modify(
                task_input, route, initial_context, run_id, session_context
            )
        if route.task_type is TaskType.OUTFIT_RECOMMEND:
            if self.llm_client is None:
                raise LlmUnavailable("outfit recommendation requires an LLM client")
            return self._run_agentic_recommend(
                task_input, route, initial_context, run_id, session_context
            )
        if route.task_type in _EXTENSION_TYPES:
            return self._run_agentic_extension(
                task_input, route, initial_context, run_id, session_context
            )
        error = ValueError(f"Unhandled task type: {route.task_type}")
        self._record_task_failure(run_id=run_id, error=error, context_pack={})
        raise error

    # --- Stage 4: agentic primary chain ----------------------------------

    def _harness(
        self,
        environment: Environment,
        *,
        target_candidates: int = 3,
        enforce_fast_path_budget: bool = False,
        model_call_limit: int | None = None,
        elapsed_time_limit: float | None = None,
        single_model_call_timeout: float | None = None,
    ) -> StyleForgeHarness:
        """Assemble the Multi-Agent Harness over one environment.

        Runtime capabilities are derived from the providers actually deployed on
        this workflow (Layer 2), so ``tools=`` changes only with real capability
        availability — never with the request.
        """
        budgeted = True
        model_limit = max(1, self.agent_model_call_limit - max(0, _SEMANTIC_ROUTING_CALLS.get() - 1))
        if model_call_limit is not None:
            model_limit = min(model_limit, max(1, int(model_call_limit)))
            budgeted = True
        elapsed_budget = self.agent_time_budget_seconds
        if elapsed_time_limit is not None and elapsed_time_limit > 0:
            elapsed_budget = min(elapsed_budget, float(elapsed_time_limit))
            budgeted = True
        call_timeout = self.agent_model_call_timeout_seconds
        if single_model_call_timeout is not None and single_model_call_timeout > 0:
            call_timeout = min(call_timeout, float(single_model_call_timeout))
            budgeted = True
        srcc_store = (
            PostgresSRCCStore(self.database_path)
            if self.state_aware_context
            else None
        )
        return StyleForgeHarness(
            llm=self.llm_client,
            environment=environment,
            runtime_capabilities=self._runtime_capabilities(),
            knowledge_retriever=self.knowledge_retriever,
            target_candidates=target_candidates,
            state_aware_context=self.state_aware_context,
            observation_archive=srcc_store,
            outfit_history=srcc_store,
            # H3a-4: layered Top-K recall over ``raw_preferences`` (recommend +
            # modify share one retriever; the Thread layer stays in
            # thread_context, two chains never promote into each other).
            memory_retriever=self.memory_retriever,
            max_model_calls=(
                model_limit if budgeted else None
            ),
            max_elapsed_seconds=(
                elapsed_budget if budgeted else None
            ),
            max_single_model_call_seconds=(
                call_timeout
                if budgeted
                else None
            ),
        )

    def _runtime_capabilities(self) -> frozenset[str]:
        """Deployed capability keys (Layer 2) from the workflow's providers."""
        caps: set[str] = set()
        if self.web_search_provider is not None and bool(
            getattr(self.web_search_provider, "available", True)
        ):
            caps.add(CAP_WEB_SEARCH)
        if self.weather_provider is not None:
            caps.add(CAP_WEATHER)
        if self.knowledge_retriever is not None:
            caps.add(CAP_KNOWLEDGE)
        if self.skills_root is not None:
            caps.add(CAP_SKILLS)
        return frozenset(caps)

    @staticmethod
    def _task_diagnostics(
        outcomes: dict[str, Any] | list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Aggregate safe wardrobe-search telemetry for response and storage."""
        outcome_list = outcomes if isinstance(outcomes, list) else [outcomes]
        allowed_keys = (
            "mode",
            "matched",
            "returned",
            "semantic_available",
            "degraded",
            "duration_ms",
            "requested_slots",
            "errors",
            "query_chars",
            "visual_color_inference",
            "structured_prefetch",
        )
        calls = [
            {key: call.get(key) for key in allowed_keys if key in call}
            for outcome in outcome_list
            for call in outcome.get("wardrobe_retrievals") or []
            if isinstance(call, dict)
        ]
        modes = list(dict.fromkeys(str(call.get("mode") or "keyword") for call in calls))
        errors = sorted(
            {str(error) for call in calls for error in call.get("errors") or [] if error}
        )
        mcp_allowed_keys = (
            "call_id",
            "server",
            "tool",
            "transport",
            "success",
            "duration_ms",
            "error_code",
            "result_chars",
            "called_at",
        )
        mcp_calls = [
            {key: call.get(key) for key in mcp_allowed_keys if key in call}
            for outcome in outcome_list
            for call in outcome.get("mcp_calls") or []
            if isinstance(call, dict)
        ]
        llm_usage = _merge_llm_usage(
            [
                outcome.get("_llm_usage") or {}
                for outcome in outcome_list
                if isinstance(outcome.get("_llm_usage"), dict)
            ]
        )
        tool_usage = _merge_tool_usage(
            [
                outcome.get("_tool_usage") or {}
                for outcome in outcome_list
                if isinstance(outcome.get("_tool_usage"), dict)
            ]
        )
        protocol_usage = _merge_protocol_usage(
            [
                outcome.get("_protocol_usage") or {}
                for outcome in outcome_list
                if isinstance(outcome.get("_protocol_usage"), dict)
            ]
        )
        state_projection_usage: dict[str, Any] = {"enabled": False}
        projection_rows = [
            usage
            for outcome in outcome_list
            for usage in [outcome.get("_state_projection_usage")]
            if isinstance(usage, dict) and usage.get("enabled")
        ]
        if projection_rows:
            state_projection_usage = {"enabled": True, "runs": len(projection_rows)}
            for key in (
                "projection_calls",
                "input_observations",
                "archived_observations",
                "masked_observations",
                "kept_raw_latest",
                "kept_raw_dependency",
                "kept_raw_unresolved_failure",
                "kept_raw_protocol",
                "duplicate_observations",
                "input_chars",
                "projected_chars",
                "recovered_calls",
                "recovered_chars",
                "outfit_version_reads",
                "history_searches",
                "archive_errors",
            ):
                state_projection_usage[key] = sum(
                    int(row.get(key) or 0) for row in projection_rows
                )
        return {
            "llm": llm_usage,
            "agent_tools": tool_usage,
            "agent_protocol": protocol_usage,
            "state_projection": state_projection_usage,
            **({"structured_context": rows} if (rows := [
                row for outcome in outcome_list for row in outcome.get("_structured_context", [])
            ]) else {}),
            "master_plans": [
                dict(outcome["master_plan"])
                for outcome in outcome_list
                if isinstance(outcome.get("master_plan"), dict)
            ],
            "semantic_required_slots": list(dict.fromkeys(
                str(slot) for outcome in outcome_list
                for slot in outcome.get("semantic_required_slots") or []
            )),
            "semantic_item_constraints": [constraint for outcome in outcome_list
                                          for constraint in outcome.get("semantic_item_constraints") or []],
            "semantic_fit_goals": [goal for outcome in outcome_list
                                   for goal in outcome.get("semantic_fit_goals") or []],
            "semantic_slot_choices": [choice for outcome in outcome_list
                                      for choice in outcome.get("semantic_slot_choices") or []],
            "semantic_preserve_slots": list(dict.fromkeys(slot for outcome in outcome_list
                                           for slot in outcome.get("semantic_preserve_slots") or [])),
            "semantic_preflight_issues": list(dict.fromkeys(
                issue for outcome in outcome_list for issue in outcome.get("semantic_preflight_issues") or []
            )),
            "batch_reviews": [
                dict(review) for outcome in outcome_list
                for review in outcome.get("batch_review_diagnostics") or []
                if isinstance(review, dict)
            ],
            "candidate_reviews": [dict(review) for outcome in outcome_list
                                  for review in outcome.get("critic_diagnostics") or []
                                  if isinstance(review, dict)],
            "candidate_revisions": [dict(candidate["revision"]) for outcome in outcome_list
                                    for candidate in outcome.get("candidates") or []
                                    if isinstance(candidate, dict) and candidate.get("revision")],
            "batch_generation_contexts": [
                dict(context) for outcome in outcome_list
                for context in outcome.get("batch_generation_contexts") or []
                if isinstance(context, dict)
            ],
            "batch_rounds": [dict(round_info) for outcome in outcome_list
                             for round_info in outcome.get("batch_round_diagnostics") or []
                             if isinstance(round_info, dict)],
            "wardrobe_retrieval": {
                "calls": len(calls),
                "modes": modes,
                "semantic_used": any(call.get("mode") in {"semantic", "hybrid"} for call in calls),
                "keyword_fallback_calls": sum(call.get("mode") == "keyword" for call in calls),
                "degraded_calls": sum(bool(call.get("degraded")) for call in calls),
                "total_duration_ms": round(
                    sum(float(call.get("duration_ms") or 0.0) for call in calls),
                    2,
                ),
                "errors": errors,
                "details": calls,
            },
            "mcp": {
                "calls": len(mcp_calls),
                "successful_calls": sum(bool(call.get("success")) for call in mcp_calls),
                "failed_calls": sum(not bool(call.get("success")) for call in mcp_calls),
                "servers": list(
                    dict.fromkeys(
                        str(call.get("server")) for call in mcp_calls if call.get("server")
                    )
                ),
                "tools": list(
                    dict.fromkeys(str(call.get("tool")) for call in mcp_calls if call.get("tool"))
                ),
                "total_duration_ms": round(
                    sum(float(call.get("duration_ms") or 0.0) for call in mcp_calls),
                    2,
                ),
                "errors": sorted(
                    {str(call.get("error_code")) for call in mcp_calls if call.get("error_code")}
                ),
                "details": mcp_calls,
            },
        }

    def _thread_context(
        self,
        session_context: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Session-scoped context for the harness (H3a-2).

        Carries the current outfit anchor plus the thread-scoped preference /
        grounding views that api.py updates right after the user message is
        accepted. A missing session yields ``None`` (no thread layer for
        single-shot callers).
        """
        if not session_context:
            return None
        task_state = task_session_from_context(session_context)
        return {
            "current_outfit_id": (
                task_state.current_outfit_id if task_state
                else session_context.get("current_outfit_id") or ""
            ),
            "current_item_ids": (
                list(task_state.current_item_ids) if task_state
                else list(session_context.get("current_item_ids") or [])
            ),
            "current_candidates": (
                [dict(value) for value in task_state.current_candidates]
                if task_state else list(session_context.get("current_candidates") or [])
            ),
            "adjustment_ledger": (
                [dict(value) for value in task_state.adjustment_ledger]
                if task_state else list(session_context.get("adjustment_ledger") or [])
            ),
            "candidate_item": (
                dict(task_state.candidate_item) if task_state and task_state.candidate_item
                else session_context.get("candidate_item")
            ),
            "session_signals": session_context.get("session_signals") or {},
            "thread_preferences": session_context.get("thread_preferences") or {},
            "thread_grounding": session_context.get("thread_grounding") or {},
            "active_task_state": (
                task_state.model_dump(mode="json") if task_state else {}
            ),
        }

    def _environment_profile(self, connection, user_id: str) -> dict[str, Any]:
        """User's default city/timezone for grounding (device → profile → global).

        Best-effort: a missing or malformed profile yields ``{}`` so grounding
        falls through to the global default instead of failing the run.
        """
        try:
            return get_environment_profile(connection, user_id)
        except Exception as error:
            logger.warning(
                "environment_profile_unavailable user_id=%s error_type=%s",
                user_id,
                type(error).__name__,
            )
            return {}

    def _raw_preferences(self, initial_context: ContextPack) -> list[Any]:
        """Normalized memory profile for the PreferenceRetriever (H3a-3).

        ``memory_profile`` may be a flat list of preference entries or a dict
        carrying a ``preferences`` key; the retriever consumes a flat list.
        """
        profile = (initial_context.user_context.preferences or {}).get("memory_profile") or []
        if isinstance(profile, dict):
            return list(profile.get("preferences") or [])
        return list(profile)

    def _preference_context(self, outcome: dict[str, Any]) -> list[dict[str, Any]]:
        """Layered Top-K preference view for the result payload (H3a-4).

        Same retriever the harness prompt actually fed the Stylist, re-run once
        over the final outcome state — so the front end renders the *new* layered
        memory context (短期/场景/长期/避免, ≤ 8 rows) instead of dumping the
        full unbounded ``memory_profile`` (~12 K chars of raw preferences).
        """
        return self.memory_retriever.retrieve("stylist", outcome)

    def _grounding_context(
        self,
        task_input: TaskExecutionInput,
        initial_context: ContextPack,
        connection,
        thread_context: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Deterministic grounding facts for one invoke (H3a-3)."""
        grounding = self.grounding_resolver.resolve(
            task_input.request,
            location_context=task_input.location_context,
            environment_profile=self._environment_profile(connection, task_input.user_id),
            thread_context=thread_context,
            capabilities=self._runtime_capabilities(),
        )
        return grounding.model_dump(mode="json")

    def _run_agentic_modify(
        self,
        task_input: TaskExecutionInput,
        route: TaskRoute,
        initial_context: ContextPack,
        run_id: str,
        session_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run OUTFIT_MODIFY through the Multi-Agent Harness as the primary chain.

        Each target outfit (an explicit ``current_outfit_id``, or every recent
        recommendation candidate — "modify all three") becomes one
        ``StyleForgeHarness.invoke`` over that snapshot as ``base_draft``; the
        batch of outcomes is wrapped into one result with one alternative per
        success. Completed alternatives are persisted to candidate_outfits so a
        later turn can re-anchor on the new outfit_id.
        """
        context_json = initial_context.model_dump(
            mode="json", exclude={"user_context": {"preferences": {"memory_profile"}}},
        )
        harnesses: list[StyleForgeHarness] = []
        try:
            if self.llm_client is None:
                raise LlmUnavailable("OUTFIT_MODIFY requires an LLM client")
            targets = self._agentic_targets(task_input, session_context)
            outcomes: list[dict[str, Any]] = []
            usage_entries: list[dict[str, Any]] = []
            memory_scheduled = False
            item_type_by_id: dict[str, str] = {}
            with database_session(self.database_path) as connection:
                wardrobe_items = list_items(connection, task_input.user_id)
                item_type_by_id = {item.item_id: item.item_type for item in wardrobe_items}
                wardrobe_incomplete = not _wardrobe_can_form_complete_outfit(item_type_by_id)
                thread_context = self._thread_context(session_context)
                historical_replaced_ids = {
                    str(item_id)
                    for row in (thread_context or {}).get("adjustment_ledger") or []
                    if isinstance(row, dict)
                    for item_id in row.get("replaced_item_ids") or []
                    if item_id
                }
                for target in targets:
                    active_task_spec = dict(route.extracted.get("task_spec") or {})
                    semantic_request = str(
                        active_task_spec.get("request") or task_input.request
                    )
                    declared_target = str(
                        route.extracted.get("target_slot") or ""
                    )
                    semantic_target_slots = (
                        [declared_target]
                        if declared_target
                        else explicit_modify_target_slots(task_input.request)
                    )
                    if not semantic_target_slots:
                        semantic_target_slots = explicit_modify_target_slots(
                            semantic_request
                        )
                    if not semantic_target_slots:
                        semantic_target_slots = [
                            str(slot)
                            for slot in route.extracted.get("required_slots") or []
                            if str(slot) in {
                                "top", "bottom", "one_piece", "footwear",
                                "outerwear", "bag", "accessory",
                            }
                        ]
                    semantic_target_slots = list(dict.fromkeys(
                        slot for slot in semantic_target_slots if slot
                    ))
                    semantic_preflight = semantic_constraint_issues(
                        wardrobe_items, route.extracted.get("item_constraints"), inventory=True,
                        slot_choices=route.extracted.get("slot_choices"),
                        required_slots=route.extracted.get("required_slots"),
                    )
                    semantic_preflight.extend(slot_choice_issues(
                        {infer_slot(item.item_type) for item in wardrobe_items
                         if item_satisfies_constraints(item, route.extracted.get("item_constraints"))},
                        route.extracted.get("slot_choices"),
                    ))
                    target_item_ids = list(target.get("item_ids") or [])
                    if not target_item_ids and target.get("outfit_id"):
                        lookup_input = task_input.model_copy(
                            update={
                                "current_outfit_id": target["outfit_id"],
                                "current_item_ids": [],
                            }
                        )
                        stored = resolve_active_outfit(connection, lookup_input, None)
                        if stored is not None:
                            target_item_ids = list(stored.item_ids)
                    target["item_ids"] = target_item_ids
                    sub_input = task_input.model_copy(
                        update={
                            "current_outfit_id": target.get("outfit_id") or "",
                            "current_item_ids": target_item_ids,
                        }
                    )
                    facts = build_facts(connection, sub_input, initial_context, wardrobe_items)
                    environment = Environment(
                        connection,
                        wardrobe_items,
                        facts,
                        search_limit=12,
                        wardrobe_retriever=self.wardrobe_retriever,
                        web_search_provider=self.web_search_provider,
                    )
                    facts.request_candidates = environment.prefetch_request_candidates(
                        task_input.request,
                        semantic_query=str(route.extracted.get("retrieval_query") or ""),
                        exclude_ids=(
                            set(target_item_ids)
                            | (
                                set()
                                if _explicit_revert_request(task_input.request)
                                else historical_replaced_ids
                            )
                        ),
                        required_slots=list(route.extracted.get("required_slots") or []),
                        slot_choices=list(route.extracted.get("slot_choices") or []),
                        item_constraints=list(route.extracted.get("item_constraints") or []),
                        fit_goals=list(route.extracted.get("fit_goals") or []),
                        anchor_item_ids=target_item_ids,
                    )
                    preflight_reason = (
                        "wardrobe_missing_semantic_evidence"
                        if semantic_preflight else "wardrobe_missing_complete_outfit_slots"
                        if wardrobe_incomplete
                        else ""
                    )
                    plan = compile_master_plan(
                        task_type=TaskType.OUTFIT_MODIFY.value,
                        target_candidates=1,
                        modify_call_timeout=self.agent_model_call_timeout_seconds,
                        needs_clarification=bool(route.extracted.get("needs_clarification")),
                        infeasible_reason=preflight_reason,
                    )
                    harness = self._harness(
                        environment,
                        target_candidates=1,
                        model_call_limit=plan.max_model_calls,
                        elapsed_time_limit=plan.max_elapsed_seconds,
                        single_model_call_timeout=plan.max_single_model_call_seconds,
                    )
                    harnesses.append(harness)
                    base_snapshot = environment.snapshot_outfit(
                        target.get("outfit_id") or "base",
                        target_item_ids,
                    )
                    fit_goals = list(route.extracted.get("fit_goals") or [])
                    ranked = rank_replacements(
                        facts.request_candidates or [], base_snapshot.items, semantic_target_slots,
                        semantic_request, fit_goals,
                    )
                    facts.request_candidates = evidence_shortlist(
                        ranked, semantic_target_slots, fit_goals,
                    )
                    modify_state = {
                            "run_id": run_id,
                            "user_id": task_input.user_id,
                            "session_id": task_input.session_id or "",
                            "request": semantic_request,
                            "task_type": TaskType.OUTFIT_MODIFY.value,
                            "task_spec": active_task_spec or route.extracted.get("task_spec"),
                            "require_user_intent": True,
                            "semantic_required_slots": list(route.extracted.get("required_slots") or []),
                            "semantic_slot_choices": list(route.extracted.get("slot_choices") or []),
                            "semantic_preserve_slots": list(route.extracted.get("preserve_slots") or []),
                            "semantic_target_slots": semantic_target_slots,
                            "semantic_item_constraints": list(route.extracted.get("item_constraints") or []),
                            "semantic_fit_goals": list(route.extracted.get("fit_goals") or []),
                            "semantic_preflight_issues": semantic_preflight,
                            "preflight_infeasible_reason": preflight_reason,
                            "route_needs_clarification": bool(
                                route.extracted.get("needs_clarification")
                            ),
                            "route_clarification_question": str(
                                route.extracted.get("clarification_question") or ""
                            ),
                            "auto_submit_after_modify": True,
                            "base_draft": Draft(outfit=base_snapshot, layers={}),
                            "thread_context": thread_context,
                            "grounding_context": self._grounding_context(
                                task_input,
                                initial_context,
                                connection,
                                thread_context,
                            ),
                            "raw_preferences": self._raw_preferences(initial_context),
                            "grounding_attempted_kinds": [],
                            "grounding_resolved_kinds": [],
                        }
                    outcome = harness.invoke_master(modify_state, plan=plan)
                    outcome["semantic_required_slots"] = list(route.extracted.get("required_slots") or [])
                    outcome["semantic_slot_choices"] = list(route.extracted.get("slot_choices") or [])
                    outcome["semantic_preserve_slots"] = list(route.extracted.get("preserve_slots") or [])
                    outcome["semantic_target_slots"] = semantic_target_slots
                    outcome["semantic_item_constraints"] = list(route.extracted.get("item_constraints") or [])
                    outcome["semantic_fit_goals"] = list(route.extracted.get("fit_goals") or [])
                    outcome["historically_replaced_item_ids"] = sorted(
                        historical_replaced_ids
                    )
                    outcome["base_fit_goal_support"] = _base_fit_goal_support(
                        wardrobe_items,
                        target_item_ids,
                        list(route.extracted.get("fit_goals") or []),
                    )
                    outcome["wardrobe_retrievals"] = list(
                        environment.wardrobe_search_diagnostics
                    )
                    outcome["mcp_calls"] = list(environment.mcp_call_traces)
                    outcome["_llm_call_count"] = harness.model_calls
                    outcome["_llm_usage"] = harness.llm_usage
                    outcome["_tool_usage"] = harness.tool_usage
                    outcome["_protocol_usage"] = harness.protocol_usage
                    outcome["_state_projection_usage"] = harness.state_projection_usage
                    if getattr(harness, "structured_context_usage", None):
                        outcome["_structured_context"] = harness.structured_context_usage
                    usage_entries.append(harness.llm_usage)
                    outcomes.append(outcome)
            diagnostics = self._task_diagnostics(outcomes)
            result = self._agentic_modify_to_result(
                task_input,
                targets,
                outcomes,
                item_type_by_id,
                evaluation_weights=self._evaluation_weights(initial_context),
            )
            result = finalize_task_result(TaskType.OUTFIT_MODIFY.value, result)
            status = str(result.get("status", "infeasible"))
            with database_session(self.database_path) as connection:
                finish_task_run(
                    connection,
                    run_id=run_id,
                    status=status,
                    context_pack=context_json,
                    result=result,
                    diagnostics=diagnostics,
                )
            if status == "completed":
                self._persist_agentic_candidate(task_input, result)
            memory_scheduled = status == "completed" and self._process_memories(task_input)
        except Exception as error:
            if harnesses:
                error.llm_usage = _merge_llm_usage([getattr(harness, "llm_usage", {}) for harness in harnesses])
            self._record_task_failure(
                run_id=run_id,
                error=error,
                context_pack=context_json,
            )
            raise
        foreground_usage = _merge_llm_usage(usage_entries)
        return {
            "run_id": run_id,
            "user_id": task_input.user_id,
            "request": task_input.request,
            "task_type": TaskType.OUTFIT_MODIFY.value,
            "selected_subgraph": "agentic_harness",
            "route": route.to_dict(),
            "status": status,
            "context_pack": context_json,
            "result": result,
            "trace": execution_trace(outcomes),
            "diagnostics": diagnostics,
            "image_endpoint_template": "/items/{item_id}/image",
            "agents": {"harness": "styleforge_harness"},
            "agentic_outcome": outcomes[0] if len(outcomes) == 1 else outcomes,
            "semantic_intent": _semantic_intent_payload(outcomes),
            "llm_enabled": True,
            "llm_call_count": sum(int(outcome.get("_llm_call_count", 0)) for outcome in outcomes),
            "llm_usage": self._usage_payload(
                foreground_usage, memory_scheduled=memory_scheduled
            ),
        }

    def _agentic_modify_to_result(
        self,
        task_input: TaskExecutionInput,
        targets: list[dict[str, Any]],
        outcomes: list[dict[str, Any]],
        item_type_by_id: dict[str, str] | None = None,
        evaluation_weights: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Wrap one or more Harness modify outcomes into the OutfitModifyResult
        contract — one alternative per successful target."""
        if not targets or not outcomes:
            message = "请先从刚才的方案中选择一套，再告诉我要修改哪一处。"
            return validate_task_result(
                TaskType.OUTFIT_MODIFY,
                {
                    "status": "needs_clarification",
                    "current_outfit_id": task_input.current_outfit_id or "",
                    "target_slot": "",
                    "replaced_item_ids": [],
                    "locked_item_ids": [],
                    "alternatives": [],
                    "message": message,
                    "clarification_question": message,
                },
            )
        if len(outcomes) == 1:
            return self._agentic_modify_outcome_to_result(
                task_input,
                targets[0],
                outcomes[0],
                item_type_by_id,
                evaluation_weights=evaluation_weights,
            )
        item_type_by_id = item_type_by_id or {}
        base_id = task_input.current_outfit_id or ""
        alternatives: list[dict[str, Any]] = []
        skipped = 0
        first_failure: dict[str, Any] | None = None
        first_success: dict[str, Any] | None = None
        for target, outcome in zip(targets, outcomes):
            alternative, reason = self._harness_modify_alternative(
                task_input,
                target,
                outcome,
                item_type_by_id,
                evaluation_weights=evaluation_weights,
            )
            if alternative is not None:
                alternatives.append(alternative)
                if first_success is None:
                    first_success = alternative
            else:
                if first_failure is None:
                    first_failure = outcome
                if reason == "skipped":
                    skipped += 1
        if not alternatives:
            if (
                first_failure is not None
                and str(first_failure.get("status")) == "needs_clarification"
            ):
                question = str(first_failure.get("clarification_question") or "需要你进一步说明")
                return validate_task_result(
                    TaskType.OUTFIT_MODIFY,
                    {
                        "status": "needs_clarification",
                        "current_outfit_id": base_id,
                        "target_slot": "",
                        "replaced_item_ids": [],
                        "locked_item_ids": [],
                        "alternatives": [],
                        "message": question,
                        "clarification_question": question,
                    },
                )
            return validate_task_result(
                TaskType.OUTFIT_MODIFY,
                {
                    "status": "infeasible",
                    "current_outfit_id": base_id,
                    "target_slot": "",
                    "replaced_item_ids": [],
                    "locked_item_ids": [],
                    "alternatives": [],
                    "message": "修改失败，请换个说法重试",
                },
            )
        all_replaced = [
            item_id
            for alternative in alternatives
            for item_id in alternative.get("replaced_item_ids", [])
        ]
        all_locked = [
            item_id
            for alternative in alternatives
            for item_id in alternative.get("locked_item_ids", [])
        ]
        all_added = [
            item_id
            for alternative in alternatives
            for item_id in alternative.get("added_item_ids", [])
        ]
        assert first_success is not None
        target_slot = ""
        changed_ids = [
            *first_success.get("replaced_item_ids", []),
            *first_success.get("added_item_ids", []),
        ]
        for item_id in changed_ids:
            item_type = item_type_by_id.get(item_id)
            if item_type:
                slot = infer_slot(item_type)
                if slot and slot != "other":
                    target_slot = slot
                    break
        detail = (
            f"已按你的要求修改 {len(alternatives)} 套"
            if not skipped
            else f"已修改 {len(alternatives)} 套，另有 {skipped} 套候选单品过少已跳过"
        )
        return validate_task_result(
            TaskType.OUTFIT_MODIFY,
            {
                "status": "completed",
                "current_outfit_id": alternatives[0]["outfit_id"],
                "source_outfit_ids": [
                    str(alternative.get("source_outfit_id") or "")
                    for alternative in alternatives
                ],
                "target_slot": target_slot,
                "replaced_item_ids": all_replaced,
                "added_item_ids": all_added,
                "locked_item_ids": all_locked,
                "alternatives": alternatives,
                "message": detail,
            },
        )

    def _agentic_modify_outcome_to_result(
        self,
        task_input: TaskExecutionInput,
        target: dict[str, Any],
        outcome: dict[str, Any],
        item_type_by_id: dict[str, str] | None = None,
        evaluation_weights: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Wrap ONE Harness modify outcome into the OutfitModifyResult contract.

        Status mapping: done-with-candidate -> completed, needs_clarification ->
        needs_clarification, otherwise infeasible. An under-sized candidate
        surfaces as a clarification (the contract requires >= 2 items).
        """
        item_type_by_id = item_type_by_id or {}
        base_id = target.get("outfit_id") or task_input.current_outfit_id or ""
        if str(outcome.get("status")) == "needs_clarification":
            question = str(outcome.get("clarification_question") or "需要你进一步说明")
            return validate_task_result(
                TaskType.OUTFIT_MODIFY,
                {
                    "status": "needs_clarification",
                    "current_outfit_id": base_id,
                    "target_slot": "",
                    "replaced_item_ids": [],
                    "locked_item_ids": [],
                    "alternatives": [],
                    "message": question,
                    "clarification_question": question,
                },
            )
        alternatives: list[dict[str, Any]] = []
        reason = "failed"
        for candidate_index, _candidate in enumerate(outcome.get("candidates") or []):
            alternative, candidate_reason = self._harness_modify_alternative(
                task_input,
                target,
                outcome,
                item_type_by_id,
                evaluation_weights=evaluation_weights,
                candidate_index=candidate_index,
            )
            if alternative is not None:
                alternatives.append(alternative)
            else:
                reason = candidate_reason
        if not alternatives:
            if any((candidate.get("_review_assessment") or {}).get("protocol_status") == "invalid"
                   for candidate in outcome.get("candidates") or []):
                return validate_task_result(TaskType.OUTFIT_MODIFY, {
                    "status": "infeasible", "current_outfit_id": base_id,
                    "target_slot": "", "alternatives": [],
                    "message": "本次未能完成搭配审校，已保留原搭配。请稍后重试。",
                })
            if reason == "session_regression":
                support = outcome.get("base_fit_goal_support") or {}
                support_rows = [
                    row for row in support.get("rows") or []
                    if isinstance(row, dict)
                ]
                if support.get("all_supported"):
                    supported = "、".join(
                        str(row.get("source_text") or "")
                        for row in support_rows
                        if row.get("supported") and row.get("source_text")
                    )
                    message = (
                        "当前搭配已经满足累计要求，已保留上一轮修改结果，"
                        "不会把之前换掉的单品加回。"
                    )
                    if supported:
                        message += f"已核对：{supported}。"
                    return validate_task_result(
                        TaskType.OUTFIT_MODIFY,
                        {
                            "status": "completed",
                            "delivery_status": "retained_satisfied",
                            "strict_alternative_count": 1,
                            "usable_alternative_count": 1,
                            "current_outfit_id": base_id,
                            "target_slot": "",
                            "replaced_item_ids": [],
                            "added_item_ids": [],
                            "locked_item_ids": list(target.get("item_ids") or []),
                            "alternatives": [{
                                "outfit_id": base_id,
                                "source_outfit_id": base_id,
                                "item_ids": list(target.get("item_ids") or []),
                                "reasoning": message,
                                "acceptance_status": "STAGED",
                                "delivery_tier": "strict_pass",
                                "retained": True,
                            }],
                            "message": message,
                        },
                    )
                verified = "、".join(
                    str(row.get("source_text") or "")
                    for row in support_rows
                    if row.get("supported") and row.get("source_text")
                )
                unresolved = "、".join(
                    str(row.get("source_text") or "")
                    for row in support_rows
                    if not row.get("supported") and row.get("source_text")
                )
                if (
                    unresolved
                    and not support.get("has_unresolved_product")
                ):
                    target_slots = list(outcome.get("semantic_target_slots") or [])
                    target_label = {
                        "outerwear": "外套",
                        "footwear": "鞋子",
                        "bottom": "下装",
                        "top": "上衣",
                        "bag": "包",
                    }.get(target_slots[0] if target_slots else "", "目标单品")
                    message = (
                        f"这次没有找到更合适的{target_label}，暂时保留当前搭配，未换回旧单品。"
                    )
                    if verified:
                        message += f"已验证满足：{verified}。"
                    message += (
                        f"现有目录无法验证：{unresolved}；"
                        "建议试穿后再确认效果。"
                    )
                    return validate_task_result(
                        TaskType.OUTFIT_MODIFY,
                        {
                            "status": "completed",
                            "delivery_status": "degraded_usable",
                            "strict_alternative_count": 0,
                            "usable_alternative_count": 1,
                            "current_outfit_id": base_id,
                            "target_slot": "",
                            "replaced_item_ids": [],
                            "added_item_ids": [],
                            "locked_item_ids": list(target.get("item_ids") or []),
                            "alternatives": [{
                                "outfit_id": base_id,
                                "source_outfit_id": base_id,
                                "item_ids": list(target.get("item_ids") or []),
                                "reasoning": message,
                                "delivery_tier": "degraded_usable",
                                "degraded_reason": f"目录无法验证：{unresolved}",
                                "acceptance_status": "DEGRADED_ACCEPTED",
                                "retained": True,
                            }],
                            "message": message,
                        },
                    )
                question = (
                    "已保留上一轮搭配，当前候选不会被用来换回旧单品。"
                    + (f"已验证满足：{verified}。" if verified else "")
                    + (f"现有目录仍无法验证：{unresolved}。" if unresolved else "")
                    + (f"你实际穿过这套时，能满足「{unresolved}」吗？" if unresolved
                       else "你希望继续调整哪一件？")
                )
                return validate_task_result(
                    TaskType.OUTFIT_MODIFY,
                    {
                        "status": "needs_clarification",
                        "current_outfit_id": base_id,
                        "target_slot": "",
                        "replaced_item_ids": [],
                        "locked_item_ids": [],
                        "alternatives": [],
                        "message": question,
                        "clarification_question": question,
                    },
                )
            if reason == "skipped":
                message = "当前搭配单品过少，请补充想怎么调整"
                return validate_task_result(
                    TaskType.OUTFIT_MODIFY,
                    {
                        "status": "needs_clarification",
                        "current_outfit_id": base_id,
                        "target_slot": "",
                        "replaced_item_ids": [],
                        "locked_item_ids": [],
                        "alternatives": [],
                        "message": message,
                        "clarification_question": message,
                    },
                )
            critic_result = outcome.get("critic_result")
            critic_feedback = (
                critic_result.get("feedback")
                if isinstance(critic_result, dict)
                else getattr(critic_result, "feedback", "")
            )
            feedback = str(outcome.get("gate_feedback") or critic_feedback or "").strip()
            if outcome.get("reviewed_candidate") is not None or outcome.get("candidates"):
                detail = f"具体原因：{feedback}" if feedback else "当前候选未通过修改条件校验。"
                question = (
                    f"现有衣橱候选未能同时满足这次修改。{detail}"
                    "你希望保留当前搭配，还是放宽其中一项要求？"
                )
                return validate_task_result(
                    TaskType.OUTFIT_MODIFY,
                    {
                        "status": "needs_clarification",
                        "current_outfit_id": base_id,
                        "target_slot": "",
                        "replaced_item_ids": [],
                        "locked_item_ids": [],
                        "alternatives": [],
                        "message": question,
                        "clarification_question": question,
                    },
                )
            if target.get("item_ids"):
                question = (
                    "已保留上一轮搭配，但当前衣橱没有找到能可靠满足本轮补充要求的替换。"
                    "请说明是接受保持现状，还是愿意放宽其中一项要求。"
                )
                return validate_task_result(
                    TaskType.OUTFIT_MODIFY,
                    {
                        "status": "needs_clarification",
                        "current_outfit_id": base_id,
                        "target_slot": "",
                        "replaced_item_ids": [],
                        "locked_item_ids": [],
                        "alternatives": [],
                        "message": question,
                        "clarification_question": question,
                    },
                )
            return validate_task_result(
                TaskType.OUTFIT_MODIFY,
                {
                    "status": "infeasible",
                    "current_outfit_id": base_id,
                    "target_slot": "",
                    "replaced_item_ids": [],
                    "locked_item_ids": [],
                    "alternatives": [],
                    "message": "修改失败，请换个说法重试",
                },
            )
        target_slot = ""
        changed_ids = [
            *alternatives[0].get("replaced_item_ids", []),
            *alternatives[0].get("added_item_ids", []),
        ]
        for item_id in changed_ids:
            item_type = item_type_by_id.get(item_id)
            if item_type:
                slot = infer_slot(item_type)
                if slot and slot != "other":
                    target_slot = slot
                    break
        all_replaced = list(
            dict.fromkeys(
                item_id
                for alternative in alternatives
                for item_id in alternative.get("replaced_item_ids", [])
            )
        )
        all_locked = list(
            dict.fromkeys(
                item_id
                for alternative in alternatives
                for item_id in alternative.get("locked_item_ids", [])
            )
        )
        all_added = list(
            dict.fromkeys(
                item_id
                for alternative in alternatives
                for item_id in alternative.get("added_item_ids", [])
            )
        )
        strict_alternatives = sum(
            alternative.get("delivery_tier") == "strict_pass"
            for alternative in alternatives
        )
        delivery_status = "strict" if strict_alternatives else "degraded_usable"
        message = f"已按你的要求生成 {len(alternatives)} 个修改方案"
        if delivery_status == "degraded_usable":
            message = f"找到 {len(alternatives)} 个替代方案。" + alternatives[0]["degraded_reason"]
        elif len(alternatives) == 1:
            message = alternatives[0]["reasoning"]
        return validate_task_result(
            TaskType.OUTFIT_MODIFY,
            {
                "status": "completed",
                "delivery_status": delivery_status,
                "strict_alternative_count": strict_alternatives,
                "usable_alternative_count": len(alternatives),
                "current_outfit_id": alternatives[0]["outfit_id"],
                "source_outfit_ids": [
                    str(alternative.get("source_outfit_id") or "")
                    for alternative in alternatives
                ],
                "target_slot": target_slot,
                "replaced_item_ids": all_replaced,
                "added_item_ids": all_added,
                "locked_item_ids": all_locked,
                "alternatives": alternatives,
                "message": message,
            },
        )

    def _harness_modify_alternative(
        self,
        task_input: TaskExecutionInput,
        target: dict[str, Any],
        outcome: dict[str, Any],
        item_type_by_id: dict[str, str],
        evaluation_weights: dict[str, Any] | None = None,
        candidate_index: int = 0,
    ) -> tuple[dict[str, Any] | None, str]:
        """One alternative from one Harness modify outcome (``candidates[0]``).

        ``replaced`` is the base target set minus the final set (the Harness
        keeps no per-op trail in the state); ``locked`` is their intersection.
        Returns ``(None, reason)`` when the outcome produced no usable candidate.
        """
        candidates = list(outcome.get("candidates") or [])
        if not candidates:
            return None, "failed"
        if candidate_index < 0 or candidate_index >= len(candidates):
            return None, "failed"
        candidate = candidates[candidate_index]
        item_ids = list(candidate.get("item_ids") or [])
        if len(item_ids) < 2:
            return None, "skipped"
        if not _complete_outfit_slots(item_ids, item_type_by_id):
            return None, "incomplete"
        try:
            outfit = _delivery_snapshot(candidate, item_ids, item_type_by_id)
        except ValueError:
            return None, "explicit_requirement_violation"
        base_item_ids = list(target.get("item_ids") or [])
        if set(item_ids) == set(base_item_ids):
            return None, "unchanged"
        if any(slot not in {infer_slot(item_type_by_id.get(uid, "")) for uid in item_ids}
               for slot in outcome.get("semantic_required_slots") or []):
            return None, "explicit_requirement_violation"
        if slot_choice_issues({infer_slot(item_type_by_id.get(uid, "")) for uid in item_ids},
                              outcome.get("semantic_slot_choices")):
            return None, "explicit_requirement_violation"
        preserved = {uid for uid in base_item_ids
                     if infer_slot(item_type_by_id.get(uid, "")) in (outcome.get("semantic_preserve_slots") or [])}
        if not preserved <= set(item_ids):
            return None, "explicit_requirement_violation"
        constraints = outcome.get("semantic_item_constraints") or []
        if constraints:
            items = list(getattr(outfit, "items", None) or [])
            if {item.item_id for item in items} != set(item_ids) or semantic_constraint_issues(
                items, constraints, slot_choices=outcome.get("semantic_slot_choices"),
                required_slots=outcome.get("semantic_required_slots"),
            ):
                return None, "explicit_requirement_violation"
        base_id = target.get("outfit_id") or task_input.current_outfit_id or ""
        revised_outfit_id = new_revision_outfit_id()
        replaced = [item_id for item_id in base_item_ids if item_id not in item_ids]
        locked = [item_id for item_id in base_item_ids if item_id in item_ids]
        added = [item_id for item_id in item_ids if item_id not in base_item_ids]
        historical_replaced = {
            str(item_id)
            for item_id in outcome.get("historically_replaced_item_ids") or []
            if item_id
        }
        if (
            historical_replaced.intersection(added)
            and not _explicit_revert_request(task_input.request)
        ):
            return None, "session_regression"
        changed_slots = list(
            dict.fromkeys(
                infer_slot(item_type_by_id.get(item_id, ""))
                for item_id in [*replaced, *added]
                if infer_slot(item_type_by_id.get(item_id, "")) not in {"", "other"}
            )
        )
        authoritative_target_slots = {
            str(slot)
            for slot in outcome.get("semantic_target_slots") or []
            if str(slot)
        }
        if authoritative_target_slots and (
            not changed_slots
            or not set(changed_slots).issubset(authoritative_target_slots)
        ):
            return None, "explicit_target_violation"
        slot_labels = {
            "top": "上衣",
            "bottom": "下装",
            "one_piece": "连衣裙",
            "footwear": "鞋履",
            "outerwear": "外套",
            "bag": "包",
            "accessory": "配饰",
        }
        changed_text = "、".join(slot_labels.get(slot, slot) for slot in changed_slots)
        if replaced and added:
            reasoning = f"已替换{changed_text or '目标单品'}，其余原搭配单品保持不变。"
        elif added:
            reasoning = (
                f"当前搭配原本没有{changed_text or '目标类别'}，"
                "已从现有衣橱补入该单品，其余原搭配单品保持不变。"
            )
        else:
            reasoning = f"已移除{changed_text or '目标单品'}，其余原搭配单品保持不变。"
        score = self._score_harness_candidate(candidate, evaluation_weights)
        acceptance_status = str(candidate.get("status") or "")
        hard_valid = _candidate_hard_valid(candidate)
        delivery = classify_outfit_delivery(
            acceptance_status=acceptance_status,
            hard_valid=hard_valid,
        )
        if not delivery.deliverable:
            return None, "delivery_gate_failed"
        degraded_reason = self._candidate_degraded_reason(candidate)
        if delivery.tier == "strict_pass" and added:
            reasoning += replacement_evidence_note(
                [item for item in getattr(outfit, "items", []) if item.item_id in added],
                outcome.get("semantic_fit_goals") or [],
            )
        if delivery.tier == "degraded_usable":
            kept = list(dict.fromkeys(
                slot_labels[slot] for uid in locked
                if (slot := infer_slot(item_type_by_id.get(uid, ""))) in slot_labels
            ))
            scope = f"这次只调整了{changed_text or '目标单品'}"
            if kept:
                scope += "，保留了原来的" + "、".join(kept)
            limits = [s for s in degraded_reason.split("；") if s and not re.search(
                r"重新检索|请确认|原搭配.*(?:缺失|未知)|审校|审核|Agent|Critic|重试|协议", s
            )]
            degraded_reason = scope + "。" + (
                "；".join(limits[:2]) if limits else "目前只能确认单品替换，无法保证整套的场合适配度。"
            )
            reasoning = degraded_reason
        alternative = {
            "outfit_id": revised_outfit_id,
            "source_outfit_id": base_id,
            "item_ids": item_ids,
            "reasoning": reasoning,
            "replaced_item_ids": replaced,
            "added_item_ids": added,
            "locked_item_ids": locked,
            "hard_valid": hard_valid,
            "score": score["score"],
            "llm_score": score["llm_score"],
            "score_details": score["score_details"],
            "dimension_scores": score["dimension_scores"],
            "evaluation_weights": score["evaluation_weights"],
            "score_source": score["score_source"],
            "acceptance_status": acceptance_status,
            "delivery_tier": delivery.tier,
            "degraded_reason": degraded_reason,
        }
        annotate_outfit_color_conflicts(alternative, list(getattr(outfit, "items", None) or []))
        return alternative, "ok"

    # --- Stage 4b: agentic primary recommend chain -----------------------

    def _run_agentic_recommend(
        self,
        task_input: TaskExecutionInput,
        route: TaskRoute,
        initial_context: ContextPack,
        run_id: str,
        session_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run OUTFIT_RECOMMEND through the Multi-Agent Harness as the primary chain.

        The semantic main agent first emits an auditable bounded plan. Ordinary
        three-look requests run one Batch Stylist and one Batch Critic turn;
        external context inserts Research + Evidence Synthesizer before that
        shared slate. A rejected slate gets at most one batched revision. The
        single outcome rides
        ``agentic_outcome`` so the front end can render the research basis; the
        ``get_weather`` fact the Research Agent actually saw (if any) rides
        ``environment_context``.

        Requires an LLM; there is no rule-based production fallback.
        """
        if self.llm_client is None:
            raise LlmUnavailable("OUTFIT_RECOMMEND requires an LLM client")
        workflow_started_at = perf_counter()
        phase_started_at = workflow_started_at
        phase_timings_ms: dict[str, float] = {}
        context_json = initial_context.model_dump(
            mode="json", exclude={"user_context": {"preferences": {"memory_profile"}}},
        )
        harness: StyleForgeHarness | None = None
        memory_scheduled = False
        try:
            thread_context = self._thread_context(session_context)
            semantic_request = str(
                (route.extracted.get("task_spec") or {}).get("request")
                or task_input.request
            )
            with database_session(self.database_path) as connection:
                wardrobe_items = list_items(connection, task_input.user_id)
                item_type_by_id = {item.item_id: item.item_type for item in wardrobe_items}
                wardrobe_incomplete = not _wardrobe_can_form_complete_outfit(item_type_by_id)
                facts = build_facts(connection, task_input, initial_context, wardrobe_items)
                grounding_context = self._grounding_context(
                    task_input, initial_context, connection, thread_context
                )
            phase_timings_ms["wardrobe_context"] = round(
                (perf_counter() - phase_started_at) * 1000.0,
                2,
            )
            phase_started_at = perf_counter()
            # No transaction is held while waiting on LLM/MCP calls. Personal
            # vector lookup opens a short-lived session only when the tool runs.
            environment = Environment(
                None,
                wardrobe_items,
                facts,
                search_limit=12,
                wardrobe_retriever=self.wardrobe_retriever,
                web_search_provider=self.web_search_provider,
                weather_provider=self.weather_provider,
                skills_root=self.skills_root,
                connection_factory=lambda: database_session(self.database_path),
            )
            facts.request_candidates = environment.prefetch_request_candidates(
                semantic_request,
                semantic_query=str(route.extracted.get("retrieval_query") or ""),
                infer_visual_colors=False,
                required_slots=list(route.extracted.get("required_slots") or []),
                slot_choices=list(route.extracted.get("slot_choices") or []),
                item_constraints=list(route.extracted.get("item_constraints") or []),
                look_briefs=list(route.extracted.get("look_briefs") or []),
                fit_goals=list(route.extracted.get("fit_goals") or []),
            )
            phase_timings_ms["candidate_prefetch"] = round(
                (perf_counter() - phase_started_at) * 1000.0,
                2,
            )
            phase_started_at = perf_counter()
            required_slots = list(route.extracted.get("required_slots") or [])
            original_item_constraints = list(route.extracted.get("item_constraints") or [])
            active_constraints, relaxed_constraints, hard_constraint_issues = (
                resolve_inventory_constraints(wardrobe_items, original_item_constraints)
            )
            item_constraints = [
                constraint.model_dump(mode="json") for constraint in active_constraints
            ]
            semantic_relaxation_issues = [
                "衣柜无联合可验证证据，已降级为偏好：" + constraint.source_text
                for constraint in relaxed_constraints
            ]
            unavailable_slots = missing_required_slots(wardrobe_items, required_slots)
            semantic_preflight = list(hard_constraint_issues)
            semantic_preflight.extend(slot_choice_issues(
                {infer_slot(item.item_type) for item in wardrobe_items
                 if item_satisfies_constraints(item, item_constraints)}, route.extracted.get("slot_choices"),
            ))
            if item_constraints and not _wardrobe_can_form_complete_outfit({
                item.item_id: item.item_type for item in wardrobe_items
                if item_satisfies_constraints(item, item_constraints)
            }):
                semantic_preflight.append("衣柜可验证候选无法构成满足明确单品约束的完整搭配")
            product_evidence = select_product_evidence_candidates(
                items=wardrobe_items,
                fit_goals=route.extracted.get("fit_goals") or [],
            )
            unresolved_product_sources = [
                group.source_text for group in product_evidence.groups
                if group.status == "unknown" and group.source_text
            ]
            unresolved_product_slots = {
                group.slot for group in product_evidence.groups
                if group.status == "unknown" and group.slot
            }
            product_candidate_labels: list[str] = []
            seen_product_ids: set[str] = set()
            requested_ids = {
                str(getattr(item, "item_id", "") or "")
                for item in facts.request_candidates or []
            }
            product_pool = list({
                str(getattr(item, "item_id", "") or ""): item
                for item in [*list(facts.request_candidates or []), *wardrobe_items]
                if str(getattr(item, "item_id", "") or "")
            }.values())

            def product_option_rank(item: Any) -> tuple[int, int, int]:
                text = " ".join(str(value or "").casefold() for value in (
                    getattr(item, "name", ""),
                    getattr(item, "item_type", ""),
                    getattr(item, "description", ""),
                ))
                visible_risk = any(marker in text for marker in (
                    "stiletto", "high heel", "sandal", "open-toe", "open toe",
                    "细高跟", "高跟", "凉鞋", "露趾",
                ))
                visible_support = any(marker in text for marker in (
                    "flat", "loafer", "sneaker", "trainer", "running shoe",
                    "平底", "乐福", "运动鞋", "跑鞋",
                ))
                item_id = str(getattr(item, "item_id", "") or "")
                return (not visible_risk, visible_support, item_id in requested_ids)

            for item in sorted(product_pool, key=product_option_rank, reverse=True):
                if not product_option_rank(item)[0]:
                    continue
                item_id = str(getattr(item, "item_id", "") or "")
                if (
                    not item_id
                    or item_id in seen_product_ids
                    or infer_slot(str(getattr(item, "item_type", "")))
                    not in unresolved_product_slots
                ):
                    continue
                seen_product_ids.add(item_id)
                label = str(
                    getattr(item, "name", "")
                    or getattr(item, "item_type", "")
                    or item_id
                ).strip()
                if label:
                    product_candidate_labels.append(label)
                if len(product_candidate_labels) >= 3:
                    break
            unresolved_product_clarification = ""
            if unresolved_product_sources:
                options = "、".join(product_candidate_labels)
                requirements = "；".join([
                    source for source in unresolved_product_sources
                    if not any(source != other and source in other for other in unresolved_product_sources)
                ][:3])
                unresolved_product_clarification = (
                    f"目录资料无法验证以下实际使用表现：{requirements}。"
                    + (
                        f"你实际穿过的 {options} 里，哪件能满足这个要求？"
                        if options
                        else "你衣柜里有实际穿过、确认能满足要求的单品吗？"
                    )
                    + "如果都没试过也可以直接说，我会按可见属性给临时方案，"
                    "并明确标注需要试穿确认。"
                )
            active_task_spec = dict(route.extracted.get("task_spec") or {})
            if active_task_spec:
                active_task_spec["item_constraints"] = item_constraints
            if unresolved_product_sources and any(
                g.get("slot") == "footwear" and g.get("capability") == "comfort"
                and g.get("source_text") in unresolved_product_sources
                for g in route.extracted.get("fit_goals") or []
            ):
                other = [g["source_text"] for g in route.extracted.get("fit_goals") or []
                         if g.get("source_text") and g["source_text"] not in unresolved_product_sources]
                context = f"搭配会保留你提到的「{other[-1]}」。" if other else ""
                unresolved_product_clarification = (
                    context + f"现有资料无法确认鞋子能否满足「{requirements}」。"
                    "你平时穿哪双鞋走路或久站最舒服？告诉我鞋名或颜色就行，我按这双来搭。"
                )
            recommend_state = {
                    "run_id": run_id,
                    "user_id": task_input.user_id,
                    "session_id": task_input.session_id or "",
                    "request": semantic_request,
                    "task_type": TaskType.OUTFIT_RECOMMEND.value,
                    "task_spec": active_task_spec or route.extracted.get("task_spec"),
                    "require_user_intent": True,
                    "semantic_required_slots": required_slots,
                    "semantic_slot_choices": list(route.extracted.get("slot_choices") or []),
                    "semantic_item_constraints": item_constraints,
                    "semantic_original_item_constraints": original_item_constraints,
                    "semantic_relaxation_issues": semantic_relaxation_issues,
                    "semantic_fit_goals": list(route.extracted.get("fit_goals") or []),
                    "unresolved_product_requirement_sources": unresolved_product_sources,
                    "unresolved_product_clarification": unresolved_product_clarification,
                    "semantic_preflight_issues": semantic_preflight,
                    "preflight_infeasible_reason": (
                        "wardrobe_missing_required_slots:" + ",".join(unavailable_slots)
                        if unavailable_slots
                        else "wardrobe_missing_semantic_evidence"
                        if semantic_preflight
                        else "wardrobe_missing_complete_outfit_slots"
                        if wardrobe_incomplete
                        else ""
                    ),
                    "auto_submit_after_modify": True,
                    "route_needs_clarification": bool(
                        route.extracted.get("needs_clarification")
                    ),
                    "route_clarification_question": str(
                        route.extracted.get("clarification_question") or ""
                    ),
                    "base_draft": Draft(
                        outfit=OutfitSnapshot(
                            outfit_id="base", item_ids=[], items=[]
                        ),
                        layers={},
                    ),
                    "thread_context": thread_context,
                    "grounding_context": grounding_context,
                    "raw_preferences": self._raw_preferences(initial_context),
                    "evaluation_weights": self._evaluation_weights(initial_context),
                    "grounding_attempted_kinds": [],
                    "grounding_resolved_kinds": [],
                }
            grounding_decision = str(grounding_context.get("decision") or "")
            needs_research = grounding_decision == "search_first" or (
                grounding_decision == "ready"
                and bool(grounding_context.get("destination_city"))
                and (bool(grounding_context.get("activity")) or grounding_context.get("reason") == "fully_grounded"
                     or bool(grounding_context.get("explicit_date")))
                and bool(grounding_context.get("date_expression") or grounding_context.get("explicit_date"))
            )
            preflight_reason = str(recommend_state["preflight_infeasible_reason"] or "")
            plan = compile_master_plan(
                task_type=TaskType.OUTFIT_RECOMMEND.value,
                target_candidates=task_input.max_results,
                needs_external_research=needs_research,
                needs_clarification=bool(route.extracted.get("needs_clarification")),
                infeasible_reason=preflight_reason,
                batch_enabled=True,
            )
            harness = self._harness(
                environment,
                target_candidates=task_input.max_results,
                enforce_fast_path_budget=True,
                model_call_limit=plan.max_model_calls,
                elapsed_time_limit=plan.max_elapsed_seconds,
                single_model_call_timeout=plan.max_single_model_call_seconds,
            )
            phase_timings_ms["harness_build"] = round(
                (perf_counter() - phase_started_at) * 1000.0,
                2,
            )
            phase_started_at = perf_counter()
            outcome = harness.invoke_master(recommend_state, plan=plan)
            phase_timings_ms["agent_execution"] = round(
                (perf_counter() - phase_started_at) * 1000.0,
                2,
            )
            phase_started_at = perf_counter()
            outcome["wardrobe_retrievals"] = list(
                environment.wardrobe_search_diagnostics
            )
            # The router's user-owned requirements survive every producer,
            # including test harnesses that do not echo the full state.
            outcome["semantic_required_slots"] = required_slots
            outcome["semantic_slot_choices"] = list(route.extracted.get("slot_choices") or [])
            outcome["semantic_item_constraints"] = item_constraints
            outcome["semantic_original_item_constraints"] = original_item_constraints
            outcome["semantic_relaxation_issues"] = semantic_relaxation_issues
            outcome["semantic_fit_goals"] = list(route.extracted.get("fit_goals") or [])
            outcome["unresolved_product_requirement_sources"] = unresolved_product_sources
            outcome["unresolved_product_clarification"] = unresolved_product_clarification
            outcome["semantic_preflight_issues"] = semantic_preflight
            for candidate in outcome.get("candidates") or []:
                outfit = candidate.get("outfit")
                if isinstance(outfit, dict):
                    try:
                        outfit = OutfitSnapshot.model_validate(outfit)
                    except ValidationError:
                        continue
                items = list(getattr(outfit, "items", None) or [])
                if not items:
                    continue
                relaxation_violations = semantic_constraint_issues(
                    items,
                    original_item_constraints,
                    slot_choices=route.extracted.get("slot_choices"),
                    required_slots=required_slots,
                )
                if relaxation_violations and candidate.get("status") in {"STAGED", "DEGRADED_ACCEPTED"}:
                    candidate["status"] = "DEGRADED_ACCEPTED"
                    candidate["_semantic_relaxation_issues"] = relaxation_violations
            outcome["mcp_calls"] = list(environment.mcp_call_traces)
            weather_facts = environment.last_weather_facts
            if os.getenv("STYLEFORGE_LOOKUP_COVERAGE", "").lower() == "true":
                outcome["web_search_has_hits"] = environment.web_search_has_hits
            model_calls = harness.model_calls
            foreground_usage = harness.llm_usage
            outcome["_llm_usage"] = foreground_usage
            outcome["_tool_usage"] = harness.tool_usage
            outcome["_protocol_usage"] = harness.protocol_usage
            outcome["_state_projection_usage"] = harness.state_projection_usage
            if getattr(harness, "structured_context_usage", None):
                outcome["_structured_context"] = harness.structured_context_usage
            # H3a: expose the layered preference view the Stylist actually
            # saw so the front end renders the bounded context (环境定位
            # + 分层偏好 + 对话上下文) instead of the full profile dump.
            outcome["preference_context"] = self._preference_context(outcome)
            diagnostics = self._task_diagnostics(outcome)
            result = self._agentic_recommend_to_result(
                task_input,
                outcome,
                item_type_by_id,
                weather_facts=weather_facts,
                llm_call_count=model_calls,
                evaluation_weights=self._evaluation_weights(initial_context),
            )
            result = finalize_task_result(TaskType.OUTFIT_RECOMMEND.value, result)
            status = str(result.get("status", "infeasible"))
            result = normalize_outfit_recommend_result(
                result,
                run_id=run_id,
                status=status,
                target_outfit_count=task_input.max_results,
            )
            phase_timings_ms["result_mapping"] = round(
                (perf_counter() - phase_started_at) * 1000.0,
                2,
            )
            phase_started_at = perf_counter()
            with database_session(self.database_path) as connection:
                finish_task_run(
                    connection,
                    run_id=run_id,
                    status=status,
                    context_pack=context_json,
                    result=result,
                    diagnostics=diagnostics,
                )
            phase_timings_ms["task_journal"] = round(
                (perf_counter() - phase_started_at) * 1000.0,
                2,
            )
            phase_started_at = perf_counter()
            if status == "completed":
                self._persist_agentic_recommend(task_input, result)
            phase_timings_ms["recommendation_persistence"] = round(
                (perf_counter() - phase_started_at) * 1000.0,
                2,
            )
            phase_started_at = perf_counter()
            if status == "completed":
                memory_scheduled = self._process_memories(task_input)
            phase_timings_ms["memory_schedule"] = round(
                (perf_counter() - phase_started_at) * 1000.0,
                2,
            )
            phase_timings_ms["total"] = round(
                (perf_counter() - workflow_started_at) * 1000.0,
                2,
            )
            diagnostics["workflow_timings_ms"] = dict(phase_timings_ms)
        except Exception as error:
            if harness is not None:
                error.llm_usage = getattr(harness, "llm_usage", {})
            self._record_task_failure(
                run_id=run_id,
                error=error,
                context_pack=context_json,
            )
            raise
        return {
            "run_id": run_id,
            "user_id": task_input.user_id,
            "request": task_input.request,
            "task_type": TaskType.OUTFIT_RECOMMEND.value,
            "selected_subgraph": "agentic_harness",
            "route": route.to_dict(),
            "status": status,
            "context_pack": context_json,
            "result": result,
            "trace": execution_trace([outcome]),
            "diagnostics": diagnostics,
            "image_endpoint_template": "/items/{item_id}/image",
            "agents": {"harness": "styleforge_harness"},
            "agentic_outcome": outcome,
            "semantic_intent": _semantic_intent_payload(outcome),
            "llm_enabled": True,
            "llm_call_count": model_calls,
            "llm_usage": self._usage_payload(
                foreground_usage, memory_scheduled=memory_scheduled
            ),
        }

    # --- Stage 4c: agentic primary extension chain ------------------------

    def _run_agentic_extension(
        self,
        task_input: TaskExecutionInput,
        route: TaskRoute,
        initial_context: ContextPack,
        run_id: str,
        session_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run the four extension task types through the Multi-Agent Harness.

        The deterministic facts (``analyze_extension_task``) are pre-computed
        here — that analysis carries Runtime Dependencies (database_path /
        knowledge_root) that must never enter the Execution State, so it is not
        a tool; it is handed to the Extension subgraph as ``extension_facts``.
        The Extension agent enriches the facts via the search tools, the closing
        node hard-validates the task contract, and ``extension_result`` rides
        ``agentic_outcome`` while preserving the public ``payload.result`` API
        contract consumed by the front end.

        Requires an LLM: no model → ``LlmUnavailable`` (503); extension tasks
        do not claim a deterministic semantic fallback.
        """
        context_json = initial_context.model_dump(
            mode="json", exclude={"user_context": {"preferences": {"memory_profile"}}},
        )
        harness: StyleForgeHarness | None = None
        memory_scheduled = False
        try:
            if self.llm_client is None:
                raise LlmUnavailable("OUTFIT extension tasks require an LLM client")
            semantic_request = str(
                (route.extracted.get("task_spec") or {}).get("request")
                or task_input.request
            )
            semantic_task_input = task_input.model_copy(update={"request": semantic_request})
            with database_session(self.database_path) as connection:
                wardrobe_items = list_items(connection, task_input.user_id)
                facts = build_facts(connection, task_input, initial_context, wardrobe_items)
                environment = Environment(
                    connection,
                    wardrobe_items,
                    facts,
                    search_limit=12,
                    wardrobe_retriever=self.wardrobe_retriever,
                    web_search_provider=self.web_search_provider,
                    weather_provider=self.weather_provider,
                    skills_root=self.skills_root,
                )
                _resolve_anchor_confirmation(task_input, task_session_from_context(session_context), route, wardrobe_items)
                semantic_request = str(
                    (route.extracted.get("task_spec") or {}).get("request")
                    or task_input.request
                )
                semantic_task_input = task_input.model_copy(update={"request": semantic_request})
                extension_analysis = analyze_extension_task(
                    database_path=self.database_path,
                    knowledge_root=self.knowledge_root,
                    task_input=semantic_task_input,
                    route=route,
                    context_pack=initial_context,
                    knowledge_retriever=self.knowledge_retriever,
                    wardrobe_retriever=self.wardrobe_retriever,
                )
                extension_facts = extension_analysis.model_dump(mode="json")
                if route.task_type == TaskType.ITEM_ADVICE:
                    prior = task_session_from_context(session_context)
                    data = extension_facts["facts"]
                    anchor_id = (data.get("anchor_item") or {}).get("item_id")
                    if (prior and prior.task_type == "item_advice" and anchor_id in prior.anchor_item_ids
                            and re.search(r"继续|再搭|换一|还有|别的|另一|其他|再来", task_input.request)
                            and not re.search(r"恢复|原样|刚才那套|上一套|再看一遍|断了", task_input.request)):
                        available = {item.item_id for item in wardrobe_items}
                        data["recent_item_looks"] = [look for look in prior.recent_item_looks if set(look) <= available]
                thread_context = self._thread_context(session_context)
                grounding_context = self._grounding_context(
                    task_input, initial_context, connection, thread_context
                )
                plan = compile_master_plan(
                    task_type=route.task_type.value,
                    target_candidates=task_input.max_results,
                    needs_external_research=(
                        str(grounding_context.get("decision") or "") == "search_first"
                    ),
                    needs_clarification=bool(route.extracted.get("needs_clarification")),
                )
                harness = self._harness(
                    environment,
                    model_call_limit=plan.max_model_calls,
                    elapsed_time_limit=plan.max_elapsed_seconds,
                    single_model_call_timeout=plan.max_single_model_call_seconds,
                )
                outcome = harness.invoke_master(
                    {
                        "run_id": run_id,
                        "user_id": task_input.user_id,
                        "session_id": task_input.session_id or "",
                        "request": semantic_request,
                        "task_type": route.task_type.value,
                        "task_spec": route.extracted.get("task_spec"),
                        "confirmed_anchor_id": str(
                            route.extracted.get("confirmed_anchor_id") or ""
                        ),
                        "require_user_intent": True,
                        "semantic_required_slots": list(route.extracted.get("required_slots") or []),
                        "semantic_slot_choices": list(route.extracted.get("slot_choices") or []),
                        "semantic_item_constraints": list(route.extracted.get("item_constraints") or []),
                        "semantic_fit_goals": list(route.extracted.get("fit_goals") or []),
                        "route_needs_clarification": bool(
                            route.extracted.get("needs_clarification")
                        ),
                        "route_clarification_question": str(
                            route.extracted.get("clarification_question") or ""
                        ),
                        "base_draft": Draft(
                            outfit=OutfitSnapshot(outfit_id="base", item_ids=[], items=[]),
                            layers={},
                        ),
                        "thread_context": thread_context,
                        "grounding_context": grounding_context,
                        "raw_preferences": self._raw_preferences(initial_context),
                        "grounding_attempted_kinds": [],
                        "grounding_resolved_kinds": [],
                        "extension_facts": extension_facts,
                    },
                    plan=plan,
                )
                outcome["wardrobe_retrievals"] = list(environment.wardrobe_search_diagnostics)
                outcome["mcp_calls"] = list(environment.mcp_call_traces)
            assert harness is not None
            outcome["semantic_required_slots"] = list(route.extracted.get("required_slots") or [])
            outcome["semantic_slot_choices"] = list(route.extracted.get("slot_choices") or [])
            outcome["semantic_item_constraints"] = list(route.extracted.get("item_constraints") or [])
            outcome["semantic_fit_goals"] = list(route.extracted.get("fit_goals") or [])
            outcome["_llm_usage"] = harness.llm_usage
            outcome["_tool_usage"] = harness.tool_usage
            outcome["_protocol_usage"] = harness.protocol_usage
            outcome["_state_projection_usage"] = harness.state_projection_usage
            if getattr(harness, "structured_context_usage", None):
                outcome["_structured_context"] = harness.structured_context_usage
            diagnostics = self._task_diagnostics(outcome)
            compatibility_retrieval = dict(
                (extension_facts.get("facts") or {}).get("compatibility_evidence")
                or {}
            )
            if compatibility_retrieval:
                diagnostics["compatibility_retrieval"] = compatibility_retrieval
            result = self._agentic_extension_to_result(task_input, outcome)
            result = finalize_task_result(route.task_type.value, result)
            candidates = extension_facts["facts"].get("anchor_candidates") or []
            if len(candidates) > 1 and result.get("status") == "needs_clarification":
                result["anchor_candidates"] = candidates[:12]
            status = str(result.get("status", "infeasible"))
            with database_session(self.database_path) as connection:
                finish_task_run(
                    connection,
                    run_id=run_id,
                    status=status,
                    context_pack=context_json,
                    result=result,
                    diagnostics=diagnostics,
                )
            memory_scheduled = status == "completed" and self._process_memories(task_input)
        except Exception as error:
            if harness is not None:
                error.llm_usage = getattr(harness, "llm_usage", {})
            self._record_task_failure(
                run_id=run_id,
                error=error,
                context_pack=context_json,
            )
            raise
        return {
            "run_id": run_id,
            "user_id": task_input.user_id,
            "request": task_input.request,
            "task_type": route.task_type.value,
            "selected_subgraph": "agentic_harness",
            "route": route.to_dict(),
            "status": status,
            "context_pack": context_json,
            "result": result,
            "trace": execution_trace([outcome]),
            "diagnostics": diagnostics,
            "image_endpoint_template": "/items/{item_id}/image",
            "agents": {"harness": "styleforge_harness"},
            "agentic_outcome": outcome,
            "semantic_intent": _semantic_intent_payload(outcome),
            "llm_enabled": True,
            "llm_call_count": harness.model_calls,
            "llm_usage": self._usage_payload(
                harness.llm_usage, memory_scheduled=memory_scheduled
            ),
        }

    def _agentic_extension_to_result(
        self,
        task_input: TaskExecutionInput,
        outcome: dict[str, Any],
    ) -> dict[str, Any]:
        """Wrap one Harness outcome into the public extension result contract.

        Three paths share the same external status model:
          * ``extension_result.status == needs_clarification`` — the closing node
            shipped a contract-shaped clarification (question inside the result);
          * Main-Graph NEEDS_CLARIFICATION — an agent subgraph
            suspended and the ClarificationNode surfaced the question;
          * otherwise — the validated task contract, verbatim (the front end's
            ``payload.result`` shape is unchanged).
        """
        del task_input
        ext = outcome.get("extension_result") or {}
        if ext.get("status") == "needs_clarification":
            result = dict(ext.get("result") or {})
            return {
                "status": "needs_clarification",
                "message": result.get("clarification_question") or "需要补充信息后才能继续。",
                **result,
            }
        if outcome.get("status") == "needs_clarification":
            question = outcome.get("clarification_question") or "需要补充信息后才能继续。"
            return {
                "status": "needs_clarification",
                "message": question,
                "clarification_question": question,
            }
        if ext:
            return {
                "status": ext.get("status", "infeasible"),
                **(ext.get("result") or {}),
            }
        return {
            "status": "failed", "retryable": True,
            "message": "本次未能生成通过校验的结果，请重试。",
        }

    def _agentic_recommend_to_result(
        self,
        task_input: TaskExecutionInput,
        outcome: dict[str, Any],
        item_type_by_id: dict[str, str] | None,
        weather_facts: Any | None = None,
        llm_call_count: int = 0,
        evaluation_weights: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Wrap one Harness outcome into the recommend result contract.

        Every StageCandidate entry becomes one recommendation; the batch
        completes when at least one survives. ``needs_clarification`` surfaces
        the Research clarification question, otherwise infeasible.
        """
        item_type_by_id = item_type_by_id or {}
        evidence = outcome.get("research_evidence")
        recommendations: list[dict[str, Any]] = []
        skipped = 0
        duplicate_skipped = 0
        unresolved_product_sources = list(dict.fromkeys(
            str(value).strip()
            for value in outcome.get("unresolved_product_requirement_sources") or []
            if str(value).strip()
        ))
        missing_slot_issues: list[str] = []
        missing_slot_issues.extend(outcome.get("semantic_preflight_issues") or [])
        missing_slot_issues.extend(outcome.get("semantic_relaxation_issues") or [])
        infeasible_reason = str(outcome.get("infeasible_reason") or "")
        if infeasible_reason.startswith("wardrobe_missing_required_slots:"):
            missing_slot_issues.append(
                "衣柜缺少用户明确要求的类别：" + infeasible_reason.partition(":")[2]
            )
        for candidate in outcome.get("candidates") or []:
            item_ids = list(candidate.get("item_ids") or [])
            if len(item_ids) < 2 or not _complete_outfit_slots(
                item_ids, item_type_by_id
            ):
                skipped += 1
                continue
            outfit_id = new_outfit_id("look")
            slot_items: dict[str, str] = {}
            for item_id in item_ids:
                slot = infer_slot(str(item_type_by_id.get(item_id, "")))
                if slot and slot != "other":
                    slot_items[slot] = item_id
            missing_slots = [
                slot for slot in outcome.get("semantic_required_slots") or []
                if slot not in slot_items
            ]
            choice_issues = slot_choice_issues(slot_items, outcome.get("semantic_slot_choices"))
            if choice_issues:
                skipped += 1
                missing_slot_issues.extend(choice_issues)
                continue
            if missing_slots:
                skipped += 1
                missing_slot_issues.append("缺少用户明确要求的类别：" + ",".join(missing_slots))
                continue
            score = self._score_harness_candidate(candidate, evaluation_weights)
            constraints = outcome.get("semantic_item_constraints") or []
            product_goals = [g for g in outcome.get("semantic_fit_goals") or []
                             if g.get("evidence_basis") == "product_verification"
                             and g.get("priority") == "required"]
            candidate_limits = list(unresolved_product_sources)
            sun, windy, _ = outdoor_needs(outcome.get("semantic_fit_goals"))
            guidance = []
            if sun:
                guidance.append("白天防晒需另确认遮挡范围和防紫外线能力，建议配合遮阳伞或宽檐帽。")
            if windy:
                guidance.append("遇到风大或降温时穿上外层，出门前确认袖长、闭合性和保暖程度。"
                                if "outerwear" in slot_items else
                                "这套缺少应对大风或降温的外层，外出需另备可闭合的长袖外套。")
            try:
                snapshot = _delivery_snapshot(candidate, item_ids, item_type_by_id)
            except ValueError:
                skipped += 1
                missing_slot_issues.append("这套的单品信息与当前衣橱不一致，已跳过")
                continue
            source_status = str(candidate.get("status") or "")
            hard_valid = _candidate_hard_valid(candidate)
            initial = classify_outfit_delivery(acceptance_status=source_status, hard_valid=hard_valid)
            if not initial.deliverable:
                skipped += 1
                missing_slot_issues.append(initial.reason)
                continue
            candidate = {**candidate, "outfit": snapshot}
            items = list(getattr(snapshot, "items", None) or [])
            meal_gap = cycling_meal_gap(outcome.get("semantic_fit_goals"), items)
            if meal_gap:
                guidance.append("这套只覆盖骑行环节，聚餐前建议加一件外搭或换常规上衣，方案中未包含替换衣物。")
            if meal_gap or (windy and "outerwear" not in slot_items):
                candidate["_semantic_relaxation_issues"] = [
                    *(candidate.get("_semantic_relaxation_issues") or []), *guidance,
                ]
                candidate["status"] = "DEGRADED_ACCEPTED"
            if constraints or product_goals:
                for issue in product_verification_issues(items, product_goals):
                    source = issue.partition("：")[2] or issue
                    if source not in candidate_limits:
                        candidate_limits.append(source)
                issues = semantic_constraint_issues(
                    items, constraints, slot_choices=outcome.get("semantic_slot_choices"),
                    required_slots=outcome.get("semantic_required_slots"),
                )
                if {item.item_id for item in items} != set(item_ids):
                    issues.append("明确要求校验缺少与候选一致的单品事实")
                if issues:
                    skipped += 1
                    missing_slot_issues.extend(issues)
                    continue
            score = self._calibrate_context_score(
                task_input.request,
                candidate,
                score,
            )
            acceptance_status = str(candidate["status"])
            if candidate_limits:
                acceptance_status = "DEGRADED_ACCEPTED"
            delivery = classify_outfit_delivery(
                acceptance_status=acceptance_status,
                hard_valid=hard_valid,
            )
            if not delivery.deliverable:
                skipped += 1
                missing_slot_issues.append(delivery.reason)
                continue
            degraded_reason = self._candidate_degraded_reason(candidate)
            if delivery.tier == "degraded_usable" and candidate.get("_only_visible_comfort_unknown"):
                if any("坐" in str(goal.get("source_text") or "") for goal in outcome.get("semantic_fit_goals") or []):
                    guidance.append("久坐是否舒服还要试穿。先坐下再起身，看看腰腹会不会勒、衣摆会不会上移。")
                else:
                    guidance.append("长时间站立或走动是否舒服，还要看实际脚感。出门前先试走，留意脚跟和前掌是否受压。")
            if candidate_limits:
                product_limit = (
                    "实际性能尚未由商品资料或试穿证明："
                    + "；".join(candidate_limits[:3])
                )
                if any(g.get("slot") == "footwear" and g.get("capability") == "comfort"
                       and g.get("source_text") in candidate_limits for g in product_goals):
                    tradeoff = str(candidate.get("_mobility_tradeoff") or "")
                    alternative = ("出门前穿这双鞋在室内试走，检查是否磨脚、掉跟或限制步幅。"
                                   "如果不合脚，保留衣服，改穿你平时走路舒服的鞋，"
                                   "替换鞋未计入本套衣橱单品。")
                    if tradeoff and tradeoff not in degraded_reason:
                        alternative = tradeoff + "。" + alternative
                    guidance.insert(0, alternative)
                    product_limit = alternative + product_limit
                degraded_reason = "；".join(
                    value for value in (degraded_reason, product_limit) if value
                )
            if delivery.tier == "degraded_usable" and not degraded_reason:
                degraded_reason = "当前衣橱中未找到完全匹配的组合，这套供你参考"
            recommendation = {
                "outfit_id": outfit_id,
                "item_ids": item_ids,
                "slot_items": slot_items,
                "hard_valid": hard_valid,
                "score": score["score"],
                "llm_score": score["llm_score"],
                "score_details": score["score_details"],
                "dimension_scores": score["dimension_scores"],
                "evaluation_weights": score["evaluation_weights"],
                "score_source": score["score_source"],
                "acceptance_status": acceptance_status,
                "delivery_tier": delivery.tier,
                "degraded_reason": degraded_reason,
                "reasons": [*guidance, *self._harness_recommend_reasons(candidate, evidence)],
            }
            annotate_outfit_color_conflicts(recommendation, items)
            recommendations.append(recommendation)
        # Optional accessories only define a distinct look when requested.
        variation_slots = set(outcome.get("semantic_required_slots") or []) & {"bag", "accessory"}
        if re.search(r"(?:换|不同|几款|几种|配哪|比较|轮换).{0,6}(?:包|配饰|首饰)", task_input.request):
            variation_slots.update({"bag", "accessory"})
        core_duplicates = 0
        unique_recommendations: list[dict[str, Any]] = []
        seen_item_sets: set[frozenset[str]] = set()
        seen_cores: set[frozenset[str]] = set()
        for recommendation in sorted(
            recommendations,
            key=lambda value: (
                value["acceptance_status"] == "STAGED",
                value["score"],
            ),
            reverse=True,
        ):
            item_set = frozenset(str(value) for value in recommendation["item_ids"])
            if item_set in seen_item_sets:
                duplicate_skipped += 1
                continue
            seen_item_sets.add(item_set)
            core = frozenset(uid for uid in item_set
                             if infer_slot(item_type_by_id.get(uid, "")) not in
                             ({"bag", "accessory"} - variation_slots))
            if core and core in seen_cores:
                core_duplicates += 1
                continue
            seen_cores.add(core)
            unique_recommendations.append(recommendation)
        recommendations = unique_recommendations
        recommendations.sort(key=lambda recommendation: -recommendation["score"])
        if outcome.get("batch_recommendation"):
            finalize_batch_reasons(recommendations)
        target_outfit_count = task_input.max_results
        verified_item_sets = {
            frozenset(recommendation["item_ids"])
            for recommendation in recommendations
            if recommendation["acceptance_status"] == "STAGED"
        }
        available_outfit_count = len(verified_item_sets)
        usable_outfit_count = len(recommendations)
        unmet_constraints = list(
            dict.fromkeys(
                str(recommendation.get("degraded_reason") or "").strip()
                for recommendation in recommendations
                if recommendation.get("acceptance_status") == "DEGRADED_ACCEPTED"
                and str(recommendation.get("degraded_reason") or "").strip()
            )
        )
        if available_outfit_count < target_outfit_count:
            if core_duplicates:
                unmet_constraints.insert(0, f"另有 {core_duplicates} 套只更换了包或配饰，衣服和鞋相同，已合并")
            unmet_constraints = list(dict.fromkeys([*unmet_constraints, *missing_slot_issues]))
        required_fit_descriptions: list[str] = []
        if not recommendations:
            required_fit_sources = list(dict.fromkeys(
                str(goal.get("source_text") or "").strip()
                for goal in outcome.get("semantic_fit_goals") or []
                if isinstance(goal, dict)
                and str(goal.get("priority") or "required") == "required"
                and str(goal.get("source_text") or "").strip()
            ))[:3]
            unmet_constraints = list(dict.fromkeys([
                *required_fit_sources,
                *unmet_constraints,
            ]))
            required_fit_descriptions = list(dict.fromkeys(
                str(goal.get("goal") or "").strip()
                for goal in outcome.get("semantic_fit_goals") or []
                if isinstance(goal, dict)
                and str(goal.get("priority") or "required") == "required"
                and str(goal.get("goal") or "").strip()
            ))[:3]
        coverage_limit_reason = ""
        if usable_outfit_count < target_outfit_count:
            if usable_outfit_count:
                coverage_limit_reason = (
                    f"当前衣橱仅找到 {usable_outfit_count} 套可交付方案，"
                    f"少于期望的 {target_outfit_count} 套；"
                )
            else:
                if required_fit_descriptions:
                    update_prefix = (
                        "加入本轮新增条件后，"
                        if "本轮补充" in task_input.request
                        else ""
                    )
                    coverage_limit_reason = (
                        f"{update_prefix}当前衣橱候选中没有完整组合能够同时满足："
                        + "；".join(required_fit_descriptions)
                        + "。没有返回违反条件的搭配。"
                        "如愿意放宽其中一项，或补充能覆盖该条件的单品，可以继续生成方案"
                    )
                else:
                    coverage_limit_reason = "当前衣橱没有找到可交付方案；"
            if unmet_constraints and not required_fit_descriptions:
                coverage_limit_reason += (
                    "主要受限于：" + "；".join(unmet_constraints[:2])
                )
            elif not unmet_constraints and not required_fit_descriptions:
                coverage_limit_reason += (
                    "其他组合重复或无法确认满足你的要求，"
                    "因此只展示可用的搭配"
                )
        # A complete outfit slate does not verify a requested external lookup.
        lookup_gap = ""
        if usable_outfit_count and outcome.get("web_search_has_hits") is False:
            request = re.sub(
                r"(?:不用|无需|不要|不必|别|不需要)(?:再)?(?:联网|上网)?(?:查|搜|核实|确认|结合)[^，。！？\n]*",
                "", task_input.request,
            )
            if re.search(
                r"(?:联网|上网)(?:查|搜)|(?:查(?:询|一下)?|核实|确认|搜索|结合)[^。！？\n]{0,48}"
                r"(?:入场|观众提示|场馆|活动信息|活动规则|应援注意事项|官方公告|着装要求|携带规定)", request
            ):
                lookup_gap = "联网检索未获得可核实的资料，相关要求仍需以官方公告为准"
                if re.search(r"演唱会|音乐节|应援", request):
                    lookup_gap = (
                        "联网检索未获得本场活动的官方信息。配色仅为造型建议，未核实官方应援色。"
                        "出发前请核对主办方的入场时间、包袋尺寸和应援物携带规定，"
                        "现场举牌时请避免遮挡他人视线"
                    )
                unmet_constraints.append(lookup_gap)
        if available_outfit_count >= target_outfit_count and not lookup_gap:
            satisfaction_status = "fully_satisfied"
        elif usable_outfit_count > 0:
            satisfaction_status = "partially_satisfied"
        else:
            satisfaction_status = "not_satisfied"
        if available_outfit_count >= target_outfit_count:
            delivery_status = "strict"
        elif usable_outfit_count > 0:
            delivery_status = "degraded_usable"
        else:
            delivery_status = "unavailable"

        satisfaction = {
            "satisfaction_status": satisfaction_status,
            "delivery_status": delivery_status,
            "target_outfit_count": target_outfit_count,
            "available_outfit_count": available_outfit_count,
            "usable_outfit_count": usable_outfit_count,
            "returned_outfit_count": len(recommendations),
            "unmet_constraints": unmet_constraints,
            "coverage_limit_reason": coverage_limit_reason,
            "set_facts": self._outfit_set_facts(recommendations, target_outfit_count),
        }
        base = {
            "environment_context": (
                {"weather": weather_facts.model_dump(mode="json")}
                if weather_facts is not None
                else {}
            ),
            "llm_enabled": True,
            "llm_call_count": llm_call_count,
        }
        if not recommendations:
            if outcome.get("status") in {"agent_protocol_error", "batch_failed"}:
                failure = outcome.get("batch_failure_reason") or "protocol_error"
                code, message = {
                    "budget_exhausted": ("BATCH_BUDGET_EXHAUSTED", "本次搭配处理达到执行上限，请重试。"),
                    "review_unavailable": ("BATCH_REVIEW_UNAVAILABLE", "搭配审核暂时未完成，请重试。"),
                    "tool_failure": ("BATCH_TOOL_FAILURE", "本次搭配工具未能正常完成，请重试。"),
                    "quality_rejected": ("BATCH_QUALITY_REJECTED", "现有组合未能确认满足你的穿搭要求，请补充可以放宽的条件。"),
                    "no_valid_candidates": ("BATCH_NO_VALID_CANDIDATES", "本次没能组合出符合要求的方案，可以重新生成。"),
                    "missing_batch_result": ("BATCH_NO_RESULT", "搭配流程未返回结果，请重试。"),
                }.get(failure, ("AGENT_PROTOCOL_ERROR", "本次处理未能完成，请重试。暂时无法判断衣橱能否满足要求。"))
                return {
                    **base, "status": "failed", "retryable": True,
                    "error_code": code, "message": message,
                    "structured_result": {
                        "status": "failed", "recommendations": [],
                        "satisfaction_status": "unknown", "delivery_status": "unknown",
                        "target_outfit_count": target_outfit_count, "returned_outfit_count": 0,
                    },
                }
            if str(outcome.get("status")) == "needs_clarification":
                question = str(outcome.get("clarification_question") or "需要你进一步说明")
                return {
                    **base,
                    "status": "needs_clarification",
                    "message": question,
                    "clarification_question": question,
                    "structured_result": {
                        "run_id": "",
                        "status": "needs_clarification",
                        "recommendations": [],
                        "satisfaction_status": "unknown",
                        "target_outfit_count": target_outfit_count,
                        "available_outfit_count": 0,
                        "returned_outfit_count": 0,
                        "unmet_constraints": [],
                    },
                }
            if unresolved_product_sources:
                question = str(
                    outcome.get("unresolved_product_clarification") or ""
                ).strip() or (
                    "衣橱资料无法确认这项实际性能。"
                    "你有亲自穿过、能满足要求的单品吗？可以告诉我是哪一件。"
                )
                return {
                    **base,
                    "status": "needs_clarification",
                    "message": question,
                    "clarification_question": question,
                    "structured_result": {
                        "run_id": "",
                        "status": "needs_clarification",
                        "recommendations": [],
                        "satisfaction_status": "unknown",
                        "target_outfit_count": target_outfit_count,
                        "available_outfit_count": 0,
                        "usable_outfit_count": 0,
                        "returned_outfit_count": 0,
                        "unmet_constraints": unresolved_product_sources,
                    },
                }
            return {
                **base,
                "status": "infeasible",
                "message": coverage_limit_reason or "本轮没有找到满足核心要求的完整搭配。",
                "structured_result": {
                    "run_id": "",
                    "status": "infeasible",
                    "recommendations": [],
                    **satisfaction,
                },
            }
        detail = f"已为你搭配 {len(recommendations)} 套方案"
        if skipped:
            detail += f"，另有 {skipped} 套不满足结构或必需类别的候选已跳过"
        if duplicate_skipped:
            detail += f"，另有 {duplicate_skipped} 套重复候选已合并"
        degraded_count = sum(
            recommendation["acceptance_status"] == "DEGRADED_ACCEPTED"
            for recommendation in recommendations
        )
        if degraded_count:
            detail += f"；其中 {degraded_count} 套为替代方案"
        if satisfaction_status != "fully_satisfied" and coverage_limit_reason:
            detail += f"；{coverage_limit_reason}"
        elif degraded_count and unmet_constraints:
            detail += "；" + unmet_constraints[0]
        terminal_status = "completed"
        if len(recommendations) < target_outfit_count:
            detail = "部分完成：" + detail
        if evidence:
            from styleforge.agentic.event_guidance import event_guidance
            detail = event_guidance(outcome).outfit_advice(task_input.request) + detail
        if lookup_gap and lookup_gap not in detail:
            detail += "。" + lookup_gap + "。"
        return {
            **base,
            "status": terminal_status,
            "message": detail,
            "structured_result": {
                "run_id": "",
                "status": terminal_status,
                "recommendations": recommendations,
                **satisfaction,
            },
        }

    @staticmethod
    def _evaluation_weights(context: ContextPack) -> dict[str, Any]:
        preferences = context.user_context.preferences or {}
        profile = preferences.get("evaluation_profile") or {}
        weights = profile.get("weights") if isinstance(profile, dict) else None
        return dict(weights) if isinstance(weights, dict) else {}

    @staticmethod
    def _score_harness_candidate(
        candidate: dict[str, Any], evaluation_weights: dict[str, Any] | None,
    ) -> dict[str, Any]:
        return score_harness_candidate(candidate, evaluation_weights)

    @staticmethod
    def _calibrate_professional_score(
        request: str, candidate: dict[str, Any], score: dict[str, Any],
    ) -> dict[str, Any]:
        return calibrate_professional_score(request, candidate, score)

    @staticmethod
    def _calibrate_context_score(
        request: str, candidate: dict[str, Any], score: dict[str, Any],
    ) -> dict[str, Any]:
        return calibrate_context_score(request, candidate, score)

    @staticmethod
    def _candidate_degraded_reason(candidate: dict[str, Any]) -> str:
        if str(candidate.get("status")) != "DEGRADED_ACCEPTED":
            return ""
        semantic_issues = [
            str(issue) for issue in candidate.get("_semantic_relaxation_issues") or []
            if str(issue)
        ]
        if semantic_issues:
            return "；".join(semantic_issues)
        review = candidate.get("review") or {}
        if hasattr(review, "model_dump"):
            review = review.model_dump(mode="json")
        if not isinstance(review, dict):
            return "审校重试达到上限"
        return MultiTaskWorkflow._review_limitation(review, candidate)

    @staticmethod
    def _review_limitation(review: dict[str, Any], candidate: dict[str, Any] | None = None) -> str:
        # Revision instructions describe a proposed change, not the delivered outfit.
        issues = [str(issue).strip() for issue in review.get("issues") or []
                  if issue and not re.search(r"批准结论|核心质量维度|审校|协议|Agent|Critic|重试上限", str(issue))]
        if issues:
            return "；".join(dict.fromkeys(issues))
        if candidate:
            summary = str(candidate.get("_review_evidence_summary") or "")
            caveats = [part.strip() for part in re.split(r"[；。]", summary)
                       if re.search(r"偏|略|不足|缺少|不够|风险|不协调|不适|受限|冲突|累|温差|无法确认|未证|存疑|起皱|不便|欠缺", part)
                       and not re.search(r"换成|改用|建议|保证|批准结论|质量维度", part)]
            if caveats:
                return "；".join(caveats)[:240]
        feedback = str(review.get("feedback") or "").strip()
        if re.search(r"缺少|缺乏|无法确认|未确认|证据不足|无法验证", feedback) and not re.search(
            r"换|改用|调整|替代|建议|增加|补充|移除|保留|删除", feedback
        ):
            return feedback
        return "当前搭配未通过完整审核，适用性仍需确认"

    @staticmethod
    def _outfit_set_facts(recommendations: list[dict[str, Any]], target_count: int) -> dict[str, Any]:
        """Measure the final collection without rewriting individual scores."""
        ranks_by_item: dict[str, list[int]] = {}
        signatures = set()
        for rank, recommendation in enumerate(recommendations, 1):
            ids = set(str(value) for value in recommendation.get("item_ids") or [])
            signatures.add(tuple(sorted(ids)))
            for item_id in sorted(ids):
                ranks_by_item.setdefault(item_id, []).append(rank)
        shared = [
            {"item_id": item_id, "ranks": ranks}
            for item_id, ranks in sorted(ranks_by_item.items()) if len(ranks) > 1
        ]
        return {
            "target_count": target_count, "returned_count": len(recommendations),
            "unique_outfit_count": len(signatures),
            "duplicate_count": len(recommendations) - len(signatures),
            "shared_items": shared,
        }

    @staticmethod
    def _calibrate_hidden_function_reason(text: str, outfit: Any) -> str:
        """Keep component facts while removing unsupported outcome guarantees."""
        items = list(getattr(outfit, "items", None) or [])
        catalog_text = " ".join(
            " ".join([
                str(getattr(item, "name", "") or ""),
                str(getattr(item, "description", "") or ""),
                *[str(value) for value in getattr(item, "features", None) or []],
            ])
            for item in items
        ).casefold()
        explicit_standing_evidence = any(marker in catalog_text for marker in (
            "久站", "long standing", "standing comfort", "all-day", "all day",
        ))
        if explicit_standing_evidence or "久站" not in text:
            return text
        clauses = re.split(r"([；。])", text)
        calibrated: list[str] = []
        for clause in clauses:
            standing_uncertainty = re.search(
                r"(?:久站[^，；。]{0,10}(?:需|未知|不确定|无法|未验证|风险|注意|仍)"
                r"|(?:需实测|需实际|未知|不确定|未验证|风险|注意)[^，；。]{0,10}久站)",
                clause,
            )
            if (
                "久站" in clause
                and (
                    any(marker in clause for marker in ("支持", "支撑", "适合", "满足", "保证", "无碍"))
                    or standing_uncertainty is None
                )
            ):
                known_feature = (
                    "商品描述包含轻垫鞋垫"
                    if any(marker in catalog_text for marker in ("padded insole", "轻垫鞋垫", "缓震鞋垫"))
                    else "鞋履仅有有限的商品结构信息"
                )
                clause = f"{known_feature}，连续久站适配性仍需实际试穿"
            calibrated.append(clause)
        return "".join(calibrated)

    @staticmethod
    def _harness_recommend_reasons(
        candidate: dict[str, Any],
        evidence: Any,
    ) -> list[str]:
        """Human-readable rationale for one Harness recommendation.

        Prefer verified review evidence. Rejected or unreviewed candidates
        expose limitations instead of repeating unsupported Stylist claims.
        Shared research context and authoritative item facts remain visible.
        """
        reasons: list[str] = []
        outfit = candidate.get("outfit")
        reasoning = str((outfit.reasoning if outfit is not None else None) or "").strip()
        review = candidate.get("review") or {}
        if hasattr(review, "model_dump"):
            review = review.model_dump()
        review_evidence = str(candidate.get("_review_evidence_summary") or "").strip()
        if review_evidence and (not review or review.get("approved")):
            reasons.append(
                MultiTaskWorkflow._calibrate_hidden_function_reason(
                    review_evidence[:240], outfit,
                )
            )
        elif reasoning and (not review or review.get("approved")):
            reasons.append(
                MultiTaskWorkflow._calibrate_hidden_function_reason(
                    reasoning[:240], outfit,
                )
            )
        if review and not review.get("approved"):
            limitation = MultiTaskWorkflow._review_limitation(review, candidate)
            if limitation:
                reasons.append(
                    "穿着限制："
                    + MultiTaskWorkflow._calibrate_hidden_function_reason(
                        str(limitation)[:240], outfit,
                    )
                )
        item_facts: list[str] = []
        for item in (getattr(outfit, "items", None) or []):
            name = str(getattr(item, "name", "") or getattr(item, "item_type", "") or "单品")
            slot = infer_slot(str(getattr(item, "item_type", "") or ""))
            color = str(getattr(item, "color", "") or "").strip().lower()
            color_source = str(getattr(item, "color_source", "catalog") or "catalog")
            features = [str(value) for value in getattr(item, "features", None) or []]
            details = [slot]
            if getattr(item, "color_conflict", False):
                details.append("目录颜色与图片识别不一致，请核对实物")
            elif color and color != "unknown":
                details.append(
                    f"{color}（视觉推断）"
                    if color_source == "visual_inference"
                    else color
                )
            if features:
                sources = feature_sources(item)
                inferred = set(sources["visual"]) - set(sources["catalog"])
                for visual in (False, True):
                    labels = [f for f in features[:3] if (f in inferred) == visual]
                    if labels:
                        details.append("/".join(labels) + ("（视觉推断）" if visual else ""))
            item_facts.append(f"{name}（{'，'.join(details)}）")
        if item_facts:
            grounded = "本套实际使用的衣柜单品：" + "；".join(item_facts)
            if grounded not in reasons:
                reasons.append(grounded)
        if evidence is not None:
            for ctx in getattr(evidence, "dress_context", None) or []:
                if ctx and ctx not in reasons:
                    reasons.append(ctx[:240])
            for theme in getattr(evidence, "theme_elements", None) or []:
                text = f"主题：{theme}"
                if text not in reasons:
                    reasons.append(text[:240])
            for uncertainty in getattr(evidence, "uncertainties", None) or []:
                text = f"（未确认）{uncertainty}"
                if text not in reasons:
                    reasons.append(text[:240])
        return reasons

    def _persist_agentic_recommend(
        self,
        task_input: TaskExecutionInput,
        result: dict[str, Any],
    ) -> None:
        """Commit each completed recommendation so a later turn can re-anchor.

        A subsequent ``在此基础上修改`` sends the chosen outfit_id back as
        ``current_outfit_id``; ``resolve_active_outfit`` resolves it via
        candidate_outfits JOIN styling_runs, so each agentic recommendation
        must land there for multi-turn modification to keep grounding.
        """
        structured = result.get("structured_result") or {}
        recommendations = structured.get("recommendations") or []
        candidates: list[OutfitCandidate] = []
        for recommendation in recommendations:
            item_ids = list(recommendation.get("item_ids") or [])
            outfit_id = str(recommendation.get("outfit_id", ""))
            if len(item_ids) < 2 or not outfit_id:
                continue
            candidates.append(
                OutfitCandidate(
                    outfit_id=outfit_id,
                    item_ids=tuple(item_ids),
                    slot_items=dict(recommendation.get("slot_items") or {}),
                    hard_valid=bool(recommendation.get("hard_valid", False)),
                    score=float(recommendation.get("score") or 0.0),
                    llm_score=(
                        float(recommendation["llm_score"])
                        if recommendation.get("llm_score") is not None
                        else None
                    ),
                    score_details=dict(recommendation.get("score_details") or {}),
                    reasons=tuple(recommendation.get("reasons") or []),
                )
            )
        if not candidates:
            return
        with database_session(self.database_path) as connection:
            styling_run_id = start_run(
                connection, TaskSpec(user_id=task_input.user_id, max_results=3)
            )
            save_candidates(connection, styling_run_id, candidates)
            finish_run(
                connection,
                RecommendationResult(
                    run_id=styling_run_id,
                    status="completed",
                    recommendations=tuple(candidates),
                ),
            )

    def _agentic_targets(
        self,
        task_input: TaskExecutionInput,
        session_context: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        """Resolve targets solely by server-owned IDs.

        An explicit ID always wins. A request for every outfit must say so.
        Otherwise the active/current outfit is the only target; array position
        is never used as an identity.
        """
        session = session_context or {}
        state = task_session_from_context(session)
        candidates = [
            {
                "outfit_id": str(candidate.get("outfit_id") or ""),
                "item_ids": list(candidate.get("item_ids") or []),
            }
            for candidate in (state.current_candidates if state else session.get("current_candidates") or [])
            if isinstance(candidate, dict) and candidate.get("outfit_id")
        ]
        by_id = {row["outfit_id"]: row for row in candidates}
        active_id = str(
            (state.current_outfit_id if state else "")
            or session.get("current_outfit_id") or ""
        )
        active_item_ids = list(
            (state.current_item_ids if state else [])
            or session.get("current_item_ids") or []
        )

        def one(outfit_id: str, item_ids: list[str] | None = None) -> list[dict[str, Any]]:
            known = by_id.get(outfit_id)
            resolved_item_ids = list(known["item_ids"]) if known else []
            if not resolved_item_ids and outfit_id == active_id:
                resolved_item_ids = active_item_ids
            if not resolved_item_ids:
                resolved_item_ids = list(item_ids or [])
            return [{
                "outfit_id": outfit_id,
                "item_ids": resolved_item_ids,
            }]

        if task_input.current_outfit_id:
            return one(task_input.current_outfit_id, list(task_input.current_item_ids))
        if _targets_all_current_candidates(task_input.request) and candidates:
            return candidates
        if active_id:
            return one(active_id, list(task_input.current_item_ids))
        if candidates:
            return [candidates[0]]
        if task_input.current_item_ids:
            return [{"outfit_id": "", "item_ids": list(task_input.current_item_ids)}]
        return []

    def _persist_agentic_candidate(
        self,
        task_input: TaskExecutionInput,
        result: dict[str, Any],
    ) -> None:
        """Commit the completed candidate so a later turn can re-anchor on it.

        resolve_active_outfit resolves ``current_outfit_id`` via
        candidate_outfits JOIN styling_runs, so the primary chain must persist
        here for multi-turn modifications to keep grounding on the latest outfit
        (the front end re-sends the new outfit_id as current_outfit_id).
        """
        alternatives = result.get("alternatives") or []
        candidates: list[OutfitCandidate] = []
        for alternative in alternatives:
            item_ids = list(alternative.get("item_ids") or [])
            outfit_id = str(alternative.get("outfit_id", ""))
            if len(item_ids) < 2 or not outfit_id:
                continue
            candidates.append(
                OutfitCandidate(
                    outfit_id=outfit_id,
                    item_ids=tuple(item_ids),
                    slot_items={},
                    hard_valid=bool(alternative.get("hard_valid", False)),
                    score=float(alternative.get("score") or 0.0),
                    llm_score=(
                        float(alternative["llm_score"])
                        if alternative.get("llm_score") is not None
                        else None
                    ),
                    score_details=dict(alternative.get("score_details") or {}),
                )
            )
        if not candidates:
            return
        with database_session(self.database_path) as connection:
            styling_run_id = start_run(
                connection, TaskSpec(user_id=task_input.user_id, max_results=3)
            )
            save_candidates(connection, styling_run_id, candidates)
            finish_run(
                connection,
                RecommendationResult(
                    run_id=styling_run_id,
                    status="completed",
                    recommendations=tuple(candidates),
                ),
            )
