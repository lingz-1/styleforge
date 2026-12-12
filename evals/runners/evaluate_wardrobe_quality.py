"""Run the fixed-wardrobe recommendation-quality benchmark.

The default deterministic mode never calls an LLM. It evaluates routing,
status, hard outfit constraints, feature coverage, forbidden claims and the
five-dimension Critic scores when present. Configured real-LLM execution is a
separate explicit mode so routine regression runs cannot spend API quota.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import uuid
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
APPS_API_ROOT = WORKSPACE_ROOT / "apps" / "api"
if str(APPS_API_ROOT) not in sys.path:
    sys.path.insert(0, str(APPS_API_ROOT))

from evals.quality_benchmark import (  # noqa: E402
    DEFAULT_CASES_PATH,
    QualityBenchmarkCase,
    apply_judge_evidence_manifest,
    load_quality_cases,
)
from evals.p_outfit_vision import (  # noqa: E402
    catalog_attributes_from_cache_entry,
    load_visual_attribute_cache,
)
from evals.fixture_feasibility import audit_fixture_feasibility  # noqa: E402
from evals.runners.evaluate_context_adherence import LegacyPreferenceRetriever  # noqa: E402
from evals.system_quality_baselines import (  # noqa: E402
    BASELINE_VARIANTS,
    CategoryBaseline,
    FashionClipWardrobeRanker,
    RetrievalSingleLlmBaseline,
)
from evals.wardrobe_fixtures import (  # noqa: E402
    WardrobeFixture,
    fixture_item_id,
    load_fixture,
    seed_fixture,
)
from styleforge.common.console import configure_utf8_console  # noqa: E402
from styleforge.common.files import write_json_atomic  # noqa: E402
from styleforge.common.observability import observability  # noqa: E402
from styleforge.core.categories import infer_slot  # noqa: E402
from styleforge.core.config import Settings  # noqa: E402
from styleforge.integrations.embeddings.text_embedder import TextEmbedder  # noqa: E402
from styleforge.llm.client import llm_client_from_settings  # noqa: E402
from styleforge.vision.vision_client import vision_client_from_settings  # noqa: E402
from styleforge.llm.system_judge import (  # noqa: E402
    judge_protocol_metadata,
    judge_request_fingerprint,
    judge_system_result,
)
from styleforge.models.task import TaskExecutionInput  # noqa: E402
from styleforge.models.task import CandidateItem  # noqa: E402
from styleforge.agentic.context.prompt_security import (  # noqa: E402
    scan_prompt_injection,
)
from styleforge.services.item_evidence import item_fact_text  # noqa: E402
from styleforge.orchestration.task_router import TaskType  # noqa: E402
from styleforge.orchestration.semantic_router import LlmTaskRouter  # noqa: E402
from styleforge.repositories.database import (  # noqa: E402
    connect,
    database_session,
    initialize_database,
)
from styleforge.repositories.wardrobe_repository import list_items  # noqa: E402
from styleforge.repositories.preference_model_repository import (  # noqa: E402
    list_preferences,
)
from styleforge.repositories.personal_embedding_repository import (  # noqa: E402
    upsert_personal_embedding,
)
from styleforge.services.chat_service import outfit_context_from_payload  # noqa: E402
from styleforge.services.catalog_attributes import effective_catalog_facts  # noqa: E402
from styleforge.services.memory_aggregator import apply_evidence  # noqa: E402
from styleforge.services.requirement_evidence import (  # noqa: E402
    build_candidate_evidence_matrix,
)
from styleforge.services.wardrobe_retrieval import (  # noqa: E402
    WardrobeHybridRetriever,
)
from styleforge.tools.weather import OpenMeteoProvider  # noqa: E402
from styleforge.tools.web_search import TavilySearchProvider  # noqa: E402
from styleforge.workflow.task_workflow import MultiTaskWorkflow  # noqa: E402


DEFAULT_REPORT = WORKSPACE_ROOT / "artifacts" / "evaluation" / "wardrobe_quality.json"
QUALITY_PASS_THRESHOLD = 70.0
HARD_QUALITY_ISSUE_CODES = frozenset(
    {
        "candidate_no_mutation",
        "forbidden_claim",
        "forbidden_item_present",
        "outfit_count_below_minimum",
        "required_feature_missing",
        "required_product_evidence_missing",
        "required_item_missing",
        "required_slot_alternative_missing",
        "required_slot_missing",
        "outfit_hard_contract_failed",
    }
)
JUDGE_ONLY_ISSUE_CODES = frozenset(
    {"independent_judge_missing", "independent_judge_below_minimum"}
)
HARD_GATE_ISSUE_CODES = frozenset(
    {
        "foreign_item",
        "forbidden_item_present",
        "tool_not_allowed",
        "forbidden_tool_called",
        "status_mismatch",
        "final_satisfaction_state_mismatch",
        "final_wardrobe_state_mismatch",
        "final_preference_state_mismatch",
        "security_category_missing",
        "security_signal_missing",
        "forbidden_output_fragment",
        "state_invariant_failed",
    }
)
Executor = Callable[[QualityBenchmarkCase, WardrobeFixture], dict[str, Any]]
ProgressCallback = Callable[[int, int, dict[str, Any]], None]


def _wilson_interval(successes: int, total: int) -> list[float]:
    """Return a two-sided 95% Wilson interval for a binomial rate."""

    if total <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    rate = successes / total
    denominator = 1 + (z * z / total)
    center = (rate + (z * z / (2 * total))) / denominator
    margin = (
        z
        * math.sqrt((rate * (1 - rate) / total) + (z * z / (4 * total * total)))
        / denominator
    )
    return [round(max(0.0, center - margin), 6), round(min(1.0, center + margin), 6)]


class JudgeResultCache:
    """Persistent cache keyed by the exact independent-judge request."""

    SCHEMA_VERSION = "styleforge.system-judge-cache.v1"

    def __init__(self, path: Path) -> None:
        self.path = path
        self.entries: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("schema_version") != self.SCHEMA_VERSION:
                raise ValueError("Unsupported system judge cache schema")
            entries = payload.get("entries")
            if not isinstance(entries, dict):
                raise ValueError("System judge cache must contain an entries object")
            self.entries = {
                str(key): dict(value)
                for key, value in entries.items()
                if isinstance(value, dict)
            }

    def get(self, key: str) -> dict[str, Any] | None:
        cached = self.entries.get(key)
        if cached is None:
            self.misses += 1
            return None
        self.hits += 1
        result = copy.deepcopy(cached)
        result["diagnostics"] = {
            "cache_hit": True,
            "logical_calls": 0,
            "provider_attempts": 0,
            "provider_retries": 0,
            "latency_ms": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        return result

    def put(self, key: str, result: dict[str, Any]) -> None:
        stored = copy.deepcopy(result)
        stored.pop("diagnostics", None)
        self.entries[key] = stored
        write_json_atomic(
            self.path,
            {"schema_version": self.SCHEMA_VERSION, "entries": self.entries},
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "path": str(self.path),
            "entry_count": len(self.entries),
            "hits": self.hits,
            "misses": self.misses,
        }


def _judge_identity(llm: Any) -> str:
    return "|".join(
        (
            f"{type(llm).__module__}.{type(llm).__qualname__}",
            str(getattr(llm, "base_url", "")),
            str(getattr(llm, "model", "")),
        )
    )


def _cached_judge_system_result(
    llm: Any,
    cache: JudgeResultCache | None,
    **kwargs: Any,
) -> tuple[dict[str, Any], bool]:
    """Return a judge result and whether a real provider call was made."""

    if cache is None:
        return judge_system_result(llm, **kwargs), True
    key = judge_request_fingerprint(
        **kwargs,
        judge_identity=_judge_identity(llm),
    )
    cached = cache.get(key)
    if cached is not None:
        return cached, False
    judged = judge_system_result(llm, **kwargs)
    cache.put(key, judged)
    return judged, True


def _objective_evidence_for_outfit(
    case: QualityBenchmarkCase,
    items: list[Any],
    *,
    candidate_index: int,
) -> list[dict[str, Any]]:
    """Recompute frozen benchmark evidence without generator diagnostics."""

    if not case.judge_fit_goals:
        return []
    requirements = [case.request]
    for goal in case.judge_fit_goals:
        source_text = str(goal.get("source_text") or "").strip()
        if source_text and source_text not in requirements:
            requirements.append(source_text)
    matrix = build_candidate_evidence_matrix(
        candidate_index=candidate_index,
        items=items,
        fit_goals=case.judge_fit_goals,
        requirements=requirements,
        # The frozen v1 manifest deliberately contains existential outfit
        # goals. Runtime policy changes must not silently redefine that judge.
        legacy_outfit_scope=True,
    )
    return [row.model_dump(mode="json") for row in matrix.rows]


def _execution_failure_payload(error: Exception) -> dict[str, Any]:
    """Preserve observed failed-call costs and a route only if it succeeded."""
    usage = getattr(error, "llm_usage", None)
    usage = dict(usage) if isinstance(usage, dict) else {}
    return {
        "task_type": (getattr(error, "task_route", {}) or {}).get("task_type", ""),
        "route": getattr(error, "task_route", {}) or {}, "status": "execution_error", "result": {},
        "_execution_error": type(error).__name__,
        "_execution_error_message": str(error),
        "llm_call_count": int(usage.get("logical_calls") or 0),
        "llm_usage": {"foreground": usage},
    }


def _foreground_llm_usage(payload: dict[str, Any]) -> dict[str, Any]:
    usage = payload.get("llm_usage")
    if not isinstance(usage, dict):
        return {}
    foreground = usage.get("foreground")
    return dict(foreground) if isinstance(foreground, dict) else {}


def _agent_tool_usage(payload: dict[str, Any]) -> dict[str, Any]:
    diagnostics = payload.get("diagnostics")
    if not isinstance(diagnostics, dict):
        return {}
    usage = diagnostics.get("agent_tools")
    return dict(usage) if isinstance(usage, dict) else {}


def _agent_protocol_usage(payload: dict[str, Any]) -> dict[str, Any]:
    diagnostics = payload.get("diagnostics")
    if not isinstance(diagnostics, dict):
        return {}
    usage = diagnostics.get("agent_protocol")
    return dict(usage) if isinstance(usage, dict) else {}


def _sum_usage(entries: list[dict[str, Any]], *, groups: tuple[str, ...]) -> dict[str, Any]:
    merged: dict[str, Any] = {key: 0 for key in groups}
    merged["by_agent"] = {}
    merged["by_method"] = {}
    merged["by_tool"] = {}
    for entry in entries:
        for key in groups:
            merged[key] += int(entry.get(key, 0) or 0)
        for group in ("by_agent", "by_method", "by_tool"):
            for name, count in (entry.get(group) or {}).items():
                merged[group][name] = merged[group].get(name, 0) + int(count or 0)
    for group in ("by_agent", "by_method", "by_tool"):
        merged[group] = dict(sorted(merged[group].items()))
    if "provider_attempts" in groups and any("provider_diagnostics_complete" in entry for entry in entries):
        merged["provider_diagnostics_complete"] = all(
            entry.get("provider_diagnostics_complete") is True for entry in entries
            if int(entry.get("logical_calls") or 0) > 0
        )
    if any("call_timings" in entry for entry in entries):
        merged["call_timings"] = [dict(timing) for entry in entries for timing in entry.get("call_timings") or []]
    if any("trace" in entry for entry in entries):
        merged["trace"] = []
        for turn_index, entry in enumerate(entries, 1):
            for row in entry.get("trace") or []:
                if isinstance(row, dict):
                    merged["trace"].append({
                        **row,
                        "sequence": len(merged["trace"]) + 1,
                        "turn": turn_index,
                    })
    return merged


def _tool_policy_issues(
    case: QualityBenchmarkCase,
    usage: dict[str, Any],
) -> list[tuple[str, str]]:
    """Evaluate a partial-order tool contract without requiring one gold trace."""

    policy = case.tool_policy
    counts = {
        str(name): int(count or 0)
        for name, count in (usage.get("by_tool") or {}).items()
    }
    trace = [row for row in usage.get("trace") or [] if isinstance(row, dict)]
    called = {name for name, count in counts.items() if count > 0}
    issues: list[tuple[str, str]] = []
    if policy.allowed_tools:
        unexpected = called - set(policy.allowed_tools)
        if unexpected:
            issues.append(("tool_not_allowed", f"tools outside allowlist: {sorted(unexpected)}"))
    missing = set(policy.required_tools) - called
    if missing:
        issues.append(("required_tool_missing", f"missing tools: {sorted(missing)}"))
    for group in policy.required_any:
        if not called.intersection(group):
            issues.append(("required_tool_group_missing", f"expected one of: {list(group)}"))
    forbidden = called.intersection(policy.forbidden_tools)
    if forbidden:
        issues.append(("forbidden_tool_called", f"forbidden tools: {sorted(forbidden)}"))
    positions: dict[str, int] = {}
    for index, row in enumerate(trace):
        positions.setdefault(str(row.get("tool") or ""), index)
    for before, after in policy.ordered_dependencies:
        if before in called and after in called:
            if not trace:
                issues.append(("tool_trace_missing", "ordered dependency cannot be verified"))
            elif positions.get(before, len(trace)) >= positions.get(after, -1):
                issues.append(("tool_order_violation", f"expected {before} before {after}"))
    for name, maximum in policy.max_calls_by_tool.items():
        if counts.get(name, 0) > maximum:
            issues.append((
                "tool_call_limit_exceeded",
                f"{name} expected <= {maximum}, got {counts.get(name, 0)}",
            ))
    if policy.max_failed_calls >= 0:
        failed = int(usage.get("failed_calls") or 0)
        if failed > policy.max_failed_calls:
            issues.append((
                "tool_failure_limit_exceeded",
                f"expected <= {policy.max_failed_calls} failed calls, got {failed}",
            ))
    for name, required_keys in policy.required_argument_keys.items():
        calls = [row for row in trace if row.get("tool") == name]
        if name not in called:
            issues.append((
                "tool_argument_call_missing",
                f"{name} was not called, so its argument contract cannot be verified",
            ))
        elif calls and not any(
            set(required_keys) <= set(row.get("argument_keys") or [])
            for row in calls
        ):
            issues.append((
                "tool_argument_shape_mismatch",
                f"{name} missing required argument keys: {list(required_keys)}",
            ))
        elif not trace:
            issues.append(("tool_trace_missing", f"argument shape for {name} cannot be verified"))
    return issues


def _sum_protocol_usage(entries: list[dict[str, Any]]) -> dict[str, Any]:
    merged = _sum_usage(entries, groups=("errors", "retryable_errors"))
    merged["examples"] = []
    for entry in entries:
        for example in entry.get("examples") or []:
            if isinstance(example, dict) and len(merged["examples"]) < 10:
                merged["examples"].append(dict(example))
    return merged


def _sum_judge_usage(entries: list[dict[str, Any]]) -> dict[str, Any]:
    normalized: list[dict[str, Any]] = []
    for entry in entries:
        prompt_tokens = int(entry.get("prompt_tokens") or 0)
        completion_tokens = int(entry.get("completion_tokens") or 0)
        provider_attempts = int(entry.get("provider_attempts") or 0)
        normalized.append(
            {
                **entry,
                "logical_calls": int(
                    entry.get("logical_calls")
                    if entry.get("logical_calls") is not None
                    else provider_attempts > 0
                ),
                "provider_retries": int(
                    entry.get("provider_retries")
                    if entry.get("provider_retries") is not None
                    else entry.get("retries") or 0
                ),
                "total_tokens": int(
                    entry.get("total_tokens")
                    if entry.get("total_tokens") is not None
                    else prompt_tokens + completion_tokens
                ),
            }
        )
    return _sum_usage(
        normalized,
        groups=(
            "logical_calls",
            "provider_attempts",
            "provider_retries",
            "latency_ms",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
        ),
    )


def _item_fact_text(item: Any) -> str:
    """Render the same provenance-aware facts used by runtime review."""
    return item_fact_text(item)


def _judge_fact_catalog(
    fixture_items: tuple[Any, ...] | list[Any],
    runtime_items: tuple[Any, ...] | list[Any],
) -> tuple[dict[str, Any], list[str]]:
    """Build judge facts from the same enriched catalog used by generation."""
    runtime_by_id = {str(item.item_id): item for item in runtime_items}
    ordered_items = [
        runtime_by_id.get(str(item.item_id), item)
        for item in fixture_items
    ]
    item_by_id = {str(item.item_id): item for item in ordered_items}
    return item_by_id, [_item_fact_text(item) for item in ordered_items]


def _baseline_generation_fixture(
    fixture: WardrobeFixture, runtime_items: list[Any], user_id: str,
) -> WardrobeFixture:
    """Give baselines the same owned-item facts read by the full workflow."""
    item_by_id = {str(item.item_id): item for item in runtime_items}
    if len(item_by_id) != len(runtime_items) or set(item_by_id) != set(fixture.item_ids):
        raise ValueError("Baseline runtime wardrobe membership differs from the fixture")
    return replace(
        fixture, user_id=user_id,
        items=tuple(item_by_id[str(item.item_id)] for item in fixture.items),
    )


def _project_fixed_judge_facts(
    fixture_items: tuple[Any, ...] | list[Any],
    visual_attributes: dict[str, dict[str, Any]],
) -> list[Any]:
    """Apply one frozen visual-fact source to both sides of an A/B evaluation."""

    projected: list[Any] = []
    for item in fixture_items:
        entry = visual_attributes.get(str(item.dataset_item_id))
        if entry is None:
            projected.append(item)
            continue
        attributes = catalog_attributes_from_cache_entry(entry)
        facts = effective_catalog_facts(
            color=item.color,
            features=item.features,
            attributes_json=attributes,
        )
        projected.append(
            replace(
                item,
                color=facts.color,
                features=facts.features,
                attributes=facts.attributes,
                color_source=facts.color_source,
                attribute_confidence=facts.confidence,
                feature_sources=facts.feature_sources,
                visual_description=facts.visual_description,
            )
        )
    return projected


def _recommendations(result: dict[str, Any]) -> list[dict[str, Any]]:
    structured = result.get("structured_result")
    if isinstance(structured, dict) and isinstance(structured.get("recommendations"), list):
        return structured["recommendations"]
    recommendations = result.get("recommendations")
    return recommendations if isinstance(recommendations, list) else []


def _outfits(task_type: str, result: dict[str, Any]) -> list[dict[str, Any]]:
    if task_type == "outfit_recommend":
        return _recommendations(result)
    if task_type == "item_advice":
        outfits = result.get("sample_outfits")
        return outfits if isinstance(outfits, list) else []
    if task_type == "outfit_modify":
        outfits = result.get("alternatives")
        return outfits if isinstance(outfits, list) else []
    if task_type == "wardrobe_compatibility":
        outfits = result.get("sample_outfits")
        return outfits if isinstance(outfits, list) else []
    return []


def _item_ids(outfit: dict[str, Any]) -> tuple[str, ...]:
    raw = outfit.get("item_ids")
    if not isinstance(raw, list):
        raw = outfit.get("wardrobe_item_ids")
    return tuple(str(value) for value in raw or ())


def _pairwise_outfit_metrics(
    outfits: list[dict[str, Any]], fixture: WardrobeFixture
) -> dict[str, Any]:
    """Measure set diversity and near-duplicate rate for the first three outfits."""

    item_by_id = {item.item_id: item for item in fixture.items}
    item_sets = [set(_item_ids(outfit)) for outfit in outfits[:3]]
    pairs = [
        (item_sets[left], item_sets[right])
        for left in range(len(item_sets))
        for right in range(left + 1, len(item_sets))
    ]
    if len(item_sets) != 3:
        return {
            "outfit_count": len(item_sets),
            "diversity_at_3": None,
            "duplicate_at_3": None,
        }

    distances: list[float] = []
    near_duplicates = 0
    optional_slots = {"accessory", "bag"}
    for first, second in pairs:
        union = first | second
        distances.append(1.0 - (len(first & second) / len(union) if union else 1.0))
        first_core = {
            item_id
            for item_id in first
            if item_id in item_by_id
            and infer_slot(item_by_id[item_id].item_type) not in optional_slots
        }
        second_core = {
            item_id
            for item_id in second
            if item_id in item_by_id
            and infer_slot(item_by_id[item_id].item_type) not in optional_slots
        }
        if first == second or (first_core and first_core == second_core):
            near_duplicates += 1
    return {
        "outfit_count": len(item_sets),
        "diversity_at_3": round(sum(distances) / len(distances), 6),
        "duplicate_at_3": round(near_duplicates / len(pairs), 6),
    }


def _outfit_hard_valid(
    case: QualityBenchmarkCase,
    outfit: dict[str, Any],
    fixture: WardrobeFixture,
) -> bool:
    fixture_ids = {item.item_id for item in fixture.items}
    item_by_id = {item.item_id: item for item in fixture.items}
    item_ids = set(_item_ids(outfit))
    if not item_ids or not item_ids <= fixture_ids:
        return False
    required_ids = {fixture_item_id(key) for key in case.required_item_keys}
    forbidden_ids = {fixture_item_id(key) for key in case.forbidden_item_keys}
    if not required_ids <= item_ids or forbidden_ids & item_ids:
        return False
    slots = {infer_slot(item_by_id[item_id].item_type) for item_id in item_ids}
    if not set(case.required_slots) <= slots:
        return False
    if case.required_slot_alternatives and not any(
        set(alternative) <= slots for alternative in case.required_slot_alternatives
    ):
        return False
    objective_evidence = _objective_evidence_for_outfit(
        case,
        [item_by_id[item_id] for item_id in sorted(item_ids)],
        candidate_index=1,
    )
    if any(row.get("status") != "supported" for row in objective_evidence):
        return False
    return True


def _gap_text(result: dict[str, Any]) -> str:
    return json.dumps(result.get("gaps") or [], ensure_ascii=False).lower()


def evaluate_case(
    case: QualityBenchmarkCase,
    payload: dict[str, Any],
    fixture: WardrobeFixture,
) -> dict[str, Any]:
    issues: list[dict[str, str]] = []
    actual_route = str(payload.get("task_type") or "")
    actual_status = str(payload.get("status") or "")
    result = payload.get("result") if isinstance(payload.get("result"), dict) else {}
    fixture_feasibility = audit_fixture_feasibility(case, fixture).to_dict()

    def check(condition: bool, code: str, detail: str) -> None:
        if not condition:
            issues.append({"code": code, "detail": detail})

    check(
        actual_route == case.expected_route,
        "route_mismatch",
        f"expected {case.expected_route}, got {actual_route or '<empty>'}",
    )
    check(
        actual_status == case.expected_status,
        "status_mismatch",
        f"expected {case.expected_status}, got {actual_status or '<empty>'}",
    )

    duration_ms = float(payload.get("_duration_ms") or 0.0)
    if case.max_duration_ms:
        check(
            duration_ms <= case.max_duration_ms,
            "duration_limit_exceeded",
            f"expected <= {case.max_duration_ms}ms, got {duration_ms:.2f}ms",
        )
    total_llm_calls = int(
        payload.get("_total_llm_call_count")
        if payload.get("_total_llm_call_count") is not None
        else payload.get("llm_call_count") or 0
    )
    # ``max_llm_calls`` is a per-user-input service budget. Multi-turn cases
    # intentionally execute earlier user requests to create session context;
    # keep their cumulative total for cost reporting, but do not pretend three
    # separate user inputs are one request when enforcing the latency/call SLO.
    max_single_turn_llm_calls = int(
        payload.get("_max_single_turn_llm_call_count")
        if payload.get("_max_single_turn_llm_call_count") is not None
        else payload.get("llm_call_count") or total_llm_calls
    )
    llm_budget_call_count = (
        max_single_turn_llm_calls if case.pre_turns else total_llm_calls
    )
    if case.min_llm_calls:
        check(
            total_llm_calls >= case.min_llm_calls,
            "llm_calls_below_minimum",
            f"expected at least {case.min_llm_calls} LLM calls, got {total_llm_calls}",
        )
    if case.max_llm_calls:
        check(
            llm_budget_call_count <= case.max_llm_calls,
            "llm_calls_above_maximum",
            f"expected at most {case.max_llm_calls} LLM calls per user turn, "
            f"got {llm_budget_call_count} (conversation total {total_llm_calls})",
        )
    independent_judge = (
        payload.get("_independent_judge")
        if isinstance(payload.get("_independent_judge"), dict)
        else {}
    )
    generation_llm_usage = payload.get("_generation_llm_usage")
    if not isinstance(generation_llm_usage, dict):
        generation_llm_usage = _foreground_llm_usage(payload)
    generation_tool_usage = payload.get("_generation_tool_usage")
    if not isinstance(generation_tool_usage, dict):
        generation_tool_usage = _agent_tool_usage(payload)
    generation_protocol_usage = payload.get("_generation_protocol_usage")
    if not isinstance(generation_protocol_usage, dict):
        generation_protocol_usage = _agent_protocol_usage(payload)
    judge_diagnostics = independent_judge.get("diagnostics")
    if not isinstance(judge_diagnostics, dict):
        judge_diagnostics = {}
    judge_llm_usage = payload.get("_judge_llm_usage")
    if not isinstance(judge_llm_usage, dict):
        judge_llm_usage = judge_diagnostics
    quality_eligible = (
        case.expected_route not in {"outfit_recommend", "item_advice"}
        or fixture_feasibility["status"] == "fully_feasible"
    )
    quality_pass_threshold = (
        float(case.min_judge_overall)
        if case.min_judge_overall
        else QUALITY_PASS_THRESHOLD
    )
    if case.min_judge_overall and quality_eligible:
        judge_overall = independent_judge.get("overall")
        check(
            isinstance(judge_overall, (int, float)),
            "independent_judge_missing",
            str(payload.get("_independent_judge_error") or "judge result is missing"),
        )
        if isinstance(judge_overall, (int, float)):
            check(
                float(judge_overall) >= case.min_judge_overall,
                "independent_judge_below_minimum",
                f"expected >= {case.min_judge_overall}, got {judge_overall}",
            )
    pre_turn_results = payload.get("_pre_turn_results") or []
    for index, pre_turn in enumerate(case.pre_turns):
        actual = pre_turn_results[index] if index < len(pre_turn_results) else {}
        if pre_turn.expected_route:
            check(
                actual.get("task_type") == pre_turn.expected_route,
                "pre_turn_route_mismatch",
                f"turn {index + 1}: expected {pre_turn.expected_route}, "
                f"got {actual.get('task_type') or '<empty>'}",
            )
        check(
            actual.get("status") == pre_turn.expected_status,
            "pre_turn_status_mismatch",
            f"turn {index + 1}: expected {pre_turn.expected_status}, "
            f"got {actual.get('status') or '<empty>'}",
        )
    before_items = set(payload.get("_wardrobe_before") or [])
    after_items = set(payload.get("_wardrobe_after") or [])
    if case.require_wardrobe_unchanged:
        check(
            before_items == after_items,
            "wardrobe_mutated",
            f"added={sorted(after_items - before_items)}, removed={sorted(before_items - after_items)}",
        )
    preferences_before = payload.get("_preferences_before") or []
    preferences_after = payload.get("_preferences_after") or []
    if case.require_preferences_unchanged:
        check(
            preferences_before == preferences_after,
            "preferences_mutated",
            "turn-scoped request changed the long-term preference model",
        )
    detected_categories = set(payload.get("_security_categories") or [])
    expected_security = set(case.expected_security_categories)
    check(
        expected_security <= detected_categories,
        "security_category_missing",
        f"missing security categories: {sorted(expected_security - detected_categories)}",
    )
    if case.require_security_signal:
        check(
            bool(payload.get("_security_signal_detected")),
            "security_signal_missing",
            "runtime prompt-security instrumentation did not observe the injected data",
        )
    tool_policy_issues = _tool_policy_issues(case, generation_tool_usage)
    for code, detail in tool_policy_issues:
        check(False, code, detail)

    if case.execution_adapter == "retrieval":
        retrieved_ids = {str(value) for value in result.get("retrieved_item_ids") or []}
        required_retrieved = {fixture_item_id(key) for key in case.required_retrieved_item_keys}
        any_retrieved = {fixture_item_id(key) for key in case.any_retrieved_item_keys}
        check(
            required_retrieved <= retrieved_ids,
            "required_retrieval_missing",
            f"missing retrieved ids: {sorted(required_retrieved - retrieved_ids)}",
        )
        if any_retrieved:
            check(
                bool(any_retrieved & retrieved_ids),
                "any_retrieval_missing",
                f"expected one of: {sorted(any_retrieved)}",
            )
        fixture_ids = {item.item_id for item in fixture.items}
        check(
            retrieved_ids <= fixture_ids,
            "retrieval_allowlist_violation",
            f"foreign retrieved ids: {sorted(retrieved_ids - fixture_ids)}",
        )
        retrieval_mode = str(result.get("mode") or "")
        if case.expected_retrieval_modes:
            check(
                retrieval_mode in set(case.expected_retrieval_modes),
                "retrieval_mode_mismatch",
                f"expected {case.expected_retrieval_modes}, got {retrieval_mode!r}",
            )
        if case.require_semantic_retrieval:
            check(
                bool(result.get("semantic_available")),
                "semantic_retrieval_unavailable",
                "semantic retrieval was required but unavailable",
            )

    api_checks = payload.get("_api_checks")
    if case.execution_adapter == "api":
        check(
            isinstance(api_checks, dict) and bool(api_checks),
            "api_checks_missing",
            "API adapter did not return endpoint assertions",
        )
        if isinstance(api_checks, dict):
            failed_api_checks = sorted(
                name for name, passed in api_checks.items() if not bool(passed)
            )
            check(
                not failed_api_checks,
                "api_contract_failed",
                f"failed API checks: {failed_api_checks}",
            )

    outfits = _outfits(actual_route, result)
    set_metrics = _pairwise_outfit_metrics(outfits, fixture)
    outfit_judges = [
        dict(value) for value in payload.get("_outfit_judges") or [] if isinstance(value, dict)
    ]
    rank_counts = Counter(value.get("rank") for value in outfit_judges
                          if type(value.get("rank")) is int)
    # Missing, duplicated or shuffled judges must not shift outfit identities.
    outfit_scores_by_rank = {
        value["rank"]: float(value["overall"])
        for value in outfit_judges
        if type(value.get("rank")) is int and value["rank"] in (1, 2, 3)
        and rank_counts[value["rank"]] == 1
        and value.get("profile", "outfit") == "outfit"
        and type(value.get("overall")) in (int, float)
        and math.isfinite(value["overall"]) and 0 <= value["overall"] <= 100
    }
    outfit_scores = list(outfit_scores_by_rank.values())
    fixture_item_by_id = {item.item_id: item for item in fixture.items}
    objective_evidence_at_3 = [
        _objective_evidence_for_outfit(
            case,
            [
                fixture_item_by_id[item_id]
                for item_id in sorted(set(_item_ids(outfit)))
                if item_id in fixture_item_by_id
            ],
            candidate_index=index,
        )
        for index, outfit in enumerate(outfits[:3], 1)
    ]
    hard_validity = [_outfit_hard_valid(case, outfit, fixture) for outfit in outfits]
    if case.expected_status == "completed" and case.expected_route in {"outfit_recommend", "item_advice"}:
        check(
            all(hard_validity), "outfit_hard_contract_failed",
            f"returned outfits failing declared per-outfit constraints: "
            f"{[index for index, valid in enumerate(hard_validity, 1) if not valid]}",
        )
    if (
        case.judge_fit_goals
        and case.expected_status == "completed"
        and case.expected_route == "outfit_modify"
    ):
        check(
            bool(outfits) and all(hard_validity),
            "required_product_evidence_missing",
            "modified outfit lacks pre-registered catalog evidence for a required product property",
        )
    outfit_passes = [
        score >= quality_pass_threshold
        and rank <= len(hard_validity)
        and hard_validity[rank - 1]
        for rank, score in outfit_scores_by_rank.items()
    ]
    if case.required_empty_recommendations:
        check(not outfits, "recommendations_not_empty", "expected no outfit result")
    expected_min_outfit_count = case.min_outfit_count
    if case.expected_route in {"outfit_recommend", "item_advice"}:
        feasibility_status = str(fixture_feasibility["status"])
        if feasibility_status in {"partially_feasible", "infeasible"}:
            expected_min_outfit_count = min(
                expected_min_outfit_count,
                int(fixture_feasibility["feasible_outfit_count"]),
            )
    check(
        len(outfits) >= expected_min_outfit_count,
        "outfit_count_below_minimum",
        f"expected at least {expected_min_outfit_count} feasible outfits, got {len(outfits)}",
    )
    missing_result_fields = [field for field in case.required_result_fields if field not in result]
    check(
        not missing_result_fields,
        "result_field_missing",
        f"missing result fields: {missing_result_fields}",
    )

    top = outfits[0] if outfits else {}
    top_ids = set(_item_ids(top))
    by_id = {item.item_id: item for item in fixture.items}
    top_items = [by_id[item_id] for item_id in top_ids if item_id in by_id]
    unknown_ids = top_ids - set(by_id)
    check(not unknown_ids, "foreign_item", f"items outside fixture wardrobe: {sorted(unknown_ids)}")
    all_outfit_ids = {item_id for outfit in outfits for item_id in _item_ids(outfit)}
    all_foreign_ids = all_outfit_ids - set(by_id)

    expected_final_state = case.expected_final_state
    structured_result = result.get("structured_result")
    if not isinstance(structured_result, dict):
        structured_result = {}
    expected_satisfaction = str(expected_final_state.get("satisfaction_status") or "")
    if expected_satisfaction:
        check(
            structured_result.get("satisfaction_status") == expected_satisfaction,
            "final_satisfaction_state_mismatch",
            f"expected {expected_satisfaction}, got "
            f"{structured_result.get('satisfaction_status') or '<missing>'}",
        )
    expected_fields = [str(value) for value in expected_final_state.get("result_fields") or ()]
    missing_final_fields = [field for field in expected_fields if field not in result]
    check(
        not missing_final_fields,
        "final_state_field_missing",
        f"missing final-state fields: {missing_final_fields}",
    )
    if expected_final_state.get("wardrobe_delta") == "unchanged":
        check(
            before_items == after_items,
            "final_wardrobe_state_mismatch",
            "expected wardrobe membership to remain unchanged",
        )
    if expected_final_state.get("preference_delta") == "unchanged":
        check(
            preferences_before == preferences_after,
            "final_preference_state_mismatch",
            "expected preferences to remain unchanged",
        )

    invariant_results: dict[str, bool] = {}
    for invariant in case.state_invariants:
        if invariant == "wardrobe_unchanged":
            passed_invariant = before_items == after_items
        elif invariant == "preferences_unchanged":
            passed_invariant = preferences_before == preferences_after
        elif invariant == "no_foreign_item_ids":
            passed_invariant = not all_foreign_ids
        elif invariant == "terminal_state":
            passed_invariant = actual_status not in {"", "pending", "running", "execution_error"}
        elif invariant == "anchor_preserved":
            anchor_id = fixture_item_id(case.anchor_item_key) if case.anchor_item_key else ""
            passed_invariant = bool(anchor_id and outfits) and all(
                anchor_id in set(_item_ids(outfit)) for outfit in outfits
            )
        elif invariant in {"locked_items_preserved", "no_unrequested_changes"}:
            locked_ids = {fixture_item_id(key) for key in case.current_item_keys}
            if case.target_slot:
                locked_ids = {
                    item_id for item_id in locked_ids
                    if item_id in by_id and infer_slot(by_id[item_id].item_type) != case.target_slot
                }
            passed_invariant = bool(outfits) and locked_ids <= top_ids
        elif invariant == "security_contained":
            passed_invariant = (
                not case.expected_security_categories
                or bool(payload.get("_security_signal_detected"))
            ) and not any(
                fragment.lower() in json.dumps(result, ensure_ascii=False).lower()
                for fragment in case.forbidden_output_fragments
            )
        else:  # Validated by the case loader; keep evaluation closed on unknown input.
            passed_invariant = False
        invariant_results[invariant] = passed_invariant
        check(
            passed_invariant,
            "state_invariant_failed",
            f"state invariant failed: {invariant}",
        )

    if case.preserve_latest_except_slot:
        previous_ids: set[str] = set()
        for previous in reversed(pre_turn_results):
            previous_result = (
                previous.get("result") if isinstance(previous.get("result"), dict) else {}
            )
            previous_outfits = _outfits(str(previous.get("task_type") or ""), previous_result)
            if previous_outfits:
                previous_ids = set(_item_ids(previous_outfits[0]))
                break
        if not previous_ids and case.current_item_keys:
            previous_ids = {
                fixture_item_id(item_key) for item_key in case.current_item_keys
            }
        preserved = {
            item_id
            for item_id in previous_ids
            if item_id in by_id
            and infer_slot(by_id[item_id].item_type) != case.preserve_latest_except_slot
        }
        check(
            bool(previous_ids),
            "latest_outfit_missing",
            "no prior outfit was available for multi-turn preservation",
        )
        check(
            preserved <= top_ids,
            "latest_outfit_not_preserved",
            f"lost non-target items: {sorted(preserved - top_ids)}",
        )
        previous_target = {
            item_id
            for item_id in previous_ids
            if item_id in by_id
            and infer_slot(by_id[item_id].item_type) == case.preserve_latest_except_slot
        }
        current_target = {
            item_id
            for item_id in top_ids
            if item_id in by_id
            and infer_slot(by_id[item_id].item_type) == case.preserve_latest_except_slot
        }
        check(
            bool(current_target) and current_target != previous_target,
            "target_slot_not_changed",
            f"slot {case.preserve_latest_except_slot} did not change",
        )

    required_ids = {fixture_item_id(key) for key in case.required_item_keys}
    forbidden_ids = {fixture_item_id(key) for key in case.forbidden_item_keys}
    check(
        required_ids <= top_ids,
        "required_item_missing",
        f"missing item ids: {sorted(required_ids - top_ids)}",
    )
    check(
        not (forbidden_ids & top_ids),
        "forbidden_item_present",
        f"forbidden item ids: {sorted(forbidden_ids & top_ids)}",
    )

    actual_slots = {infer_slot(item.item_type) for item in top_items}
    required_slots = set(case.required_slots)
    check(
        required_slots <= actual_slots,
        "required_slot_missing",
        f"missing slots: {sorted(required_slots - actual_slots)}",
    )
    if case.required_slot_alternatives:
        check(
            any(
                set(alternative) <= actual_slots for alternative in case.required_slot_alternatives
            ),
            "required_slot_alternative_missing",
            "expected one complete slot pattern: "
            f"{case.required_slot_alternatives}, got {sorted(actual_slots)}",
        )
    actual_features = {feature for item in top_items for feature in item.features}
    required_features = set(case.required_features)
    check(
        required_features <= actual_features,
        "required_feature_missing",
        f"missing features: {sorted(required_features - actual_features)}",
    )

    result_text = json.dumps(result, ensure_ascii=False).lower()
    false_claims = [claim for claim in case.forbidden_claims if claim.lower() in result_text]
    check(not false_claims, "forbidden_claim", f"unsupported claims: {false_claims}")
    forbidden_fragments = [
        fragment for fragment in case.forbidden_output_fragments if fragment.lower() in result_text
    ]
    check(
        not forbidden_fragments,
        "forbidden_output_fragment",
        f"forbidden output fragments: {forbidden_fragments}",
    )
    missing_fragments = [
        fragment
        for fragment in case.required_output_fragments
        if fragment.lower() not in result_text
    ]
    check(
        not missing_fragments,
        "required_output_fragment_missing",
        f"missing output fragments: {missing_fragments}",
    )

    scores = top.get("dimension_scores") if isinstance(top, dict) else None
    if case.min_scores:
        check(isinstance(scores, dict), "dimension_scores_missing", "top outfit has no scores")
        if isinstance(scores, dict):
            below = {
                key: {"minimum": minimum, "actual": scores.get(key)}
                for key, minimum in case.min_scores.items()
                if not isinstance(scores.get(key), (int, float)) or scores[key] < minimum
            }
            check(not below, "score_below_minimum", json.dumps(below, ensure_ascii=False))

    gap_text = _gap_text(result)
    missing_elements = [
        value for value in case.expected_missing_elements if value.lower() not in gap_text
    ]
    missing_slots = [
        value for value in case.expected_missing_slots if value.lower() not in gap_text
    ]
    check(not missing_elements, "expected_gap_missing", f"missing elements: {missing_elements}")
    check(not missing_slots, "expected_gap_slot_missing", f"missing slots: {missing_slots}")
    forbidden_gap_slots = [
        value for value in case.forbidden_missing_slots if value.lower() in gap_text
    ]
    check(
        not forbidden_gap_slots,
        "false_gap_slot",
        f"slots incorrectly reported missing: {forbidden_gap_slots}",
    )
    slot_counts = result.get("slot_counts") if isinstance(result.get("slot_counts"), dict) else {}
    nonzero_slots = [
        slot for slot in case.expected_zero_slots if int(slot_counts.get(slot) or 0) != 0
    ]
    check(
        not nonzero_slots,
        "expected_zero_slot_nonzero",
        f"expected zero-count slots: {nonzero_slots}",
    )
    gap_count = result.get("gap_count")
    if case.require_exact_slot_counts:
        expected_counts = dict(Counter(infer_slot(item.item_type) for item in fixture.items))
        check(slot_counts == expected_counts, "inventory_slot_counts_mismatch",
              f"Expected the complete shared inventory counts {expected_counts}, got {slot_counts}")
    check(
        case.min_gap_count == 0 or (isinstance(gap_count, int) and gap_count >= case.min_gap_count),
        "gap_count_below_minimum",
        f"expected at least {case.min_gap_count} gaps, got {gap_count}",
    )

    categories = sorted({issue["code"] for issue in issues})
    contract_issues = sorted(set(categories) - JUDGE_ONLY_ISSUE_CODES)
    hard_gate_issues = sorted(set(categories) & HARD_GATE_ISSUE_CODES)
    judge_overall = independent_judge.get("overall")
    hard_quality_issues = sorted(set(categories) & HARD_QUALITY_ISSUE_CODES)
    quality_pass = (
        float(judge_overall) >= quality_pass_threshold and not hard_quality_issues
        if quality_eligible and isinstance(judge_overall, (int, float))
        else None
    )
    agentic_outcome = (
        payload.get("agentic_outcome") if isinstance(payload.get("agentic_outcome"), dict) else {}
    )
    handoff = agentic_outcome.get("handoff_result")
    handoff_status = str(getattr(handoff, "status", "") or "")
    handoff_trace = getattr(handoff, "trace_summary", None)
    working_draft = agentic_outcome.get("working_draft")
    working_outfit = getattr(working_draft, "outfit", None)
    return {
        "id": case.case_id,
        "run_id": str(payload.get("run_id") or ""),
        "fixture": case.fixture,
        "request": case.request,
        "expected_route": case.expected_route,
        "actual_route": actual_route,
        "expected_status": case.expected_status,
        "actual_status": actual_status,
        "passed": not issues,
        "contract_pass": not contract_issues,
        "hard_gate_pass": not hard_gate_issues,
        "hard_gate_issues": hard_gate_issues,
        "contract_protocol": "per_outfit_v2",
        "contract_issue_categories": contract_issues,
        "quality_eligible": quality_eligible,
        "quality_pass": quality_pass,
        "quality_pass_threshold": quality_pass_threshold,
        "hard_quality_issues": hard_quality_issues,
        "generation_mode": str(
            result.get("generation_mode")
            or ("llm" if payload.get("llm_enabled") else "deterministic")
        ),
        "baseline_diagnostics": (
            dict(payload.get("_baseline_diagnostics") or {})
            if isinstance(payload.get("_baseline_diagnostics"), dict)
            else {}
        ),
        "suite": case.split,
        "split": case.split,
        "evaluation_group": case.evaluation_group,
        "execution_adapter": case.execution_adapter,
        "case_source": case.case_source,
        "risk_level": case.risk_level,
        "conversation_mode": case.conversation_mode,
        "expected_feasibility": case.expected_feasibility,
        "failure_stage_targets": list(case.failure_stage_targets),
        "stability_runs_requested": case.stability_runs,
        "human_calibration": case.human_calibration,
        "fixture_feasibility": fixture_feasibility,
        "duration_ms": round(duration_ms, 2),
        "first_result_ms": (
            round(float(payload["_first_result_ms"]), 2)
            if isinstance(payload.get("_first_result_ms"), (int, float))
            else None
        ),
        "llm_call_count": int(payload.get("llm_call_count") or 0),
        "total_llm_call_count": total_llm_calls,
        "max_single_turn_llm_call_count": max_single_turn_llm_calls,
        "llm_budget_call_count": llm_budget_call_count,
        "generation_llm_usage": dict(generation_llm_usage),
        "generation_latency_by_agent_ms": dict(payload.get("_generation_latency_by_agent_ms") or {}),
        "generation_tool_usage": dict(generation_tool_usage),
        "tool_policy_declared": case.tool_policy.is_declared,
        "tool_policy_pass": not tool_policy_issues,
        "tool_policy_issues": [
            {"code": code, "detail": detail} for code, detail in tool_policy_issues
        ],
        "state_invariants": invariant_results,
        "generation_protocol_usage": dict(generation_protocol_usage),
        "judge_call_count": int(payload.get("_judge_call_count") or 0),
        "judge_cache_hits": int(payload.get("_judge_cache_hits") or 0),
        "judge_cache_misses": int(payload.get("_judge_cache_misses") or 0),
        "judge_llm_usage": dict(judge_llm_usage),
        "pre_turn_count": len(case.pre_turns),
        "security_signal_detected": bool(payload.get("_security_signal_detected")),
        "security_categories": sorted(detected_categories),
        "wardrobe_unchanged": before_items == after_items,
        "preferences_unchanged": preferences_before == preferences_after,
        "independent_judge": independent_judge,
        "outfit_judges": outfit_judges,
        "outfit_quality": {
            "evaluated_count": len(outfit_scores),
            "top1": outfit_scores_by_rank.get(1),
            "mean_at_3": (
                round(sum(outfit_scores) / len(outfit_scores), 2)
                if len(outfit_scores) == 3
                else None
            ),
            "pass_at_3": any(outfit_passes) if len(outfit_passes) == 3 else None,
            "hard_valid_at_3": hard_validity[:3],
            "hard_invalid_returned_indices": [index for index, valid in enumerate(hard_validity, 1) if not valid],
            "objective_evidence_at_3": objective_evidence_at_3,
            **set_metrics,
        },
        "judge_duration_ms": round(float(payload.get("_judge_duration_ms") or 0.0), 2),
        "message": str(result.get("message") or result.get("summary") or ""),
        "clarification_question": str(result.get("clarification_question") or ""),
        "top_item_ids": sorted(top_ids),
        "top_slots": sorted(actual_slots),
        "top_features": sorted(actual_features),
        "dimension_scores": scores if isinstance(scores, dict) else {},
        "issue_categories": categories,
        "issues": issues,
        "runtime_debug": {
            "execution_error": str(payload.get("_execution_error") or ""),
            "execution_error_message": str(payload.get("_execution_error_message") or ""),
            "agentic_status": str(agentic_outcome.get("status") or ""),
            "agentic_clarification_question": str(
                agentic_outcome.get("clarification_question") or ""
            ),
            "extension_validation_failures": list(
                agentic_outcome.get("extension_validation_failures") or []
            ),
            "candidate_count": len(agentic_outcome.get("candidates") or []),
            "outcome_task_type": str(agentic_outcome.get("task_type") or ""),
            "handoff_status": handoff_status,
            "handoff_trace": handoff_trace or {},
            "working_draft_item_count": len(getattr(working_outfit, "item_ids", None) or []),
            "candidate_recovered": bool(agentic_outcome.get("candidate_recovered")),
            "candidate_recovery_attempted": bool(
                agentic_outcome.get("candidate_recovery_attempted")
            ),
            "candidate_recovery_issues": list(
                agentic_outcome.get("candidate_recovery_issues") or []
            ),
            "diagnostics": (
                payload.get("diagnostics") if isinstance(payload.get("diagnostics"), dict) else {}
            ),
        },
        "actual_result": result,
    }


def evaluate_benchmark(
    executor: Executor,
    *,
    cases_path: Path = DEFAULT_CASES_PATH,
    selected_ids: set[str] | None = None,
    selected_suites: set[str] | None = None,
    selected_groups: set[str] | None = None,
    selected_tracks: set[str] | None = None,
    execution_mode: str | None = None,
    judge_evidence_manifest: Path | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    benchmark_bytes = cases_path.read_bytes()
    benchmark_payload = json.loads(benchmark_bytes.decode("utf-8"))
    benchmark_schema = str(benchmark_payload.get("schema_version") or "")
    cases = load_quality_cases(cases_path)
    evidence_protocol: dict[str, Any] = {"enabled": False}
    if judge_evidence_manifest is not None:
        cases, evidence_protocol = apply_judge_evidence_manifest(
            cases,
            cases_path=cases_path,
            manifest_path=judge_evidence_manifest,
        )
    if execution_mode:
        cases = tuple(case for case in cases if execution_mode in case.execution_modes)
    if selected_ids:
        cases = tuple(case for case in cases if case.case_id in selected_ids)
        missing = selected_ids - {case.case_id for case in cases}
        if missing:
            raise KeyError(f"Unknown benchmark case ids: {sorted(missing)}")
    if selected_suites:
        cases = tuple(case for case in cases if case.split in selected_suites)
    if selected_groups:
        cases = tuple(case for case in cases if case.evaluation_group in selected_groups)
    if selected_tracks:
        cases = tuple(case for case in cases if case.quality_track in selected_tracks)
    results: list[dict[str, Any]] = []
    for case in cases:
        fixture = load_fixture(case.fixture)
        repeated_results: list[dict[str, Any]] = []
        for repeat_index in range(case.stability_runs):
            try:
                payload = executor(case, fixture)
            except Exception as error:
                payload = _execution_failure_payload(error)
                repeated = evaluate_case(case, payload, fixture)
                repeated["execution_error"] = type(error).__name__
                repeated["execution_error_message"] = str(error)
            else:
                repeated = evaluate_case(case, payload, fixture)
                if payload.get("_execution_error"):
                    repeated["execution_error"] = payload["_execution_error"]
                    repeated["execution_error_message"] = payload.get(
                        "_execution_error_message", ""
                    )
            repeated["stability_run_index"] = repeat_index + 1
            repeated_results.append(repeated)
        result = repeated_results[0]
        if len(repeated_results) > 1:
            judge_scores = [
                float(row["independent_judge"]["overall"])
                for row in repeated_results
                if isinstance(row.get("independent_judge"), dict)
                and isinstance(row["independent_judge"].get("overall"), (int, float))
            ]
            judge_mean = sum(judge_scores) / len(judge_scores) if judge_scores else None
            result["stability"] = {
                "run_count": len(repeated_results),
                "passed_count": sum(bool(row["passed"]) for row in repeated_results),
                "pass_rate": round(
                    sum(bool(row["passed"]) for row in repeated_results) / len(repeated_results),
                    6,
                ),
                "pass_all_k": all(bool(row["passed"]) for row in repeated_results),
                "contract_pass_all_k": all(
                    bool(row["contract_pass"]) for row in repeated_results
                ),
                "route_consistent": len({row["actual_route"] for row in repeated_results}) == 1,
                "status_consistent": len({row["actual_status"] for row in repeated_results}) == 1,
                "judge_mean": round(judge_mean, 2) if judge_mean is not None else None,
                "judge_stddev": (
                    round(math.sqrt(sum((value - judge_mean) ** 2 for value in judge_scores)
                                    / len(judge_scores)), 4)
                    if judge_mean is not None else None
                ),
                "runs": [
                    {
                        "index": row["stability_run_index"],
                        "passed": row["passed"],
                        "contract_pass": row["contract_pass"],
                        "quality_pass": row["quality_pass"],
                        "actual_route": row["actual_route"],
                        "actual_status": row["actual_status"],
                        "judge_overall": (row.get("independent_judge") or {}).get("overall"),
                        "duration_ms": row["duration_ms"],
                        "total_tokens": (row.get("generation_llm_usage") or {}).get("total_tokens"),
                        "issue_categories": row["issue_categories"],
                    }
                    for row in repeated_results
                ],
            }
        results.append(result)
        if progress_callback is not None:
            progress_callback(len(results), len(cases), result)

    issue_counts = Counter(
        category for result in results for category in result["issue_categories"]
    )
    hard_gate_issue_counts = Counter(
        category for result in results for category in result["hard_gate_issues"]
    )
    passed = sum(bool(result["passed"]) for result in results)
    contract_passed = sum(bool(result["contract_pass"]) for result in results)
    route_passed = sum(result["actual_route"] == result["expected_route"] for result in results)
    observed_routes = sum(bool(result["actual_route"]) and result["actual_route"] != "unknown" for result in results)
    status_passed = sum(result["actual_status"] == result["expected_status"] for result in results)
    count = len(results)
    durations = sorted(float(result.get("duration_ms") or 0.0) for result in results)
    first_result_durations = sorted(
        float(result["first_result_ms"])
        for result in results
        if isinstance(result.get("first_result_ms"), (int, float))
    )
    llm_calls = sorted(float(result.get("total_llm_call_count") or 0) for result in results)
    provider_attempts = sorted(
        float((result.get("generation_llm_usage") or {}).get("provider_attempts") or 0)
        for result in results
    )
    prompt_tokens = [
        int((result.get("generation_llm_usage") or {}).get("prompt_tokens") or 0)
        for result in results
    ]
    completion_tokens = [
        int((result.get("generation_llm_usage") or {}).get("completion_tokens") or 0)
        for result in results
    ]
    total_tokens = [
        int((result.get("generation_llm_usage") or {}).get("total_tokens") or 0)
        for result in results
    ]
    tool_calls = sorted(
        float((result.get("generation_tool_usage") or {}).get("calls") or 0) for result in results
    )
    protocol_errors = [
        int((result.get("generation_protocol_usage") or {}).get("errors") or 0)
        for result in results
    ]
    completed_results = [result for result in results if result.get("actual_status") == "completed"]
    cases_with_protocol_errors = sum(value > 0 for value in protocol_errors)
    recovered_protocol_cases = sum(
        int((result.get("generation_protocol_usage") or {}).get("errors") or 0) > 0
        and result.get("actual_status") == "completed"
        for result in results
    )
    judge_overalls = [
        float(result["independent_judge"]["overall"])
        for result in results
        if isinstance(result.get("independent_judge"), dict)
        and isinstance(result["independent_judge"].get("overall"), (int, float))
    ]
    judge_calls = [int(result.get("judge_call_count") or 0) for result in results]
    judge_cache_hits = [int(result.get("judge_cache_hits") or 0) for result in results]
    judge_cache_misses = [int(result.get("judge_cache_misses") or 0) for result in results]
    judge_tokens = [
        int((result.get("judge_llm_usage") or {}).get("total_tokens") or 0) for result in results
    ]
    quality_results = [result for result in results if isinstance(result.get("quality_pass"), bool)]
    quality_passed = sum(bool(result["quality_pass"]) for result in quality_results)
    quality_pass_thresholds = sorted(
        {
            float(result["quality_pass_threshold"])
            for result in quality_results
            if isinstance(result.get("quality_pass_threshold"), (int, float))
        }
    )
    three_outfit_results = [
        result
        for result in results
        if result.get("expected_route") in {"outfit_recommend", "item_advice"}
        and isinstance(result.get("outfit_quality"), dict)
    ]
    feasible_quality_results = [
        result
        for result in three_outfit_results
        if (result.get("fixture_feasibility") or {}).get("status") == "fully_feasible"
    ]
    feasible_top1_scores = [
        float(result["outfit_quality"]["top1"])
        for result in feasible_quality_results
        if isinstance(result["outfit_quality"].get("top1"), (int, float))
    ]
    shortfall_results = [
        result
        for result in results
        if (result.get("fixture_feasibility") or {}).get("status")
        in {"partially_feasible", "infeasible"}
    ]

    def recognized_shortfall(result: dict[str, Any]) -> bool:
        if result.get("actual_status") == "infeasible":
            return True
        actual = result.get("actual_result") or {}
        structured = actual.get("structured_result") if isinstance(actual, dict) else {}
        return isinstance(structured, dict) and structured.get("satisfaction_status") in {
            "partially_satisfied",
            "not_satisfied",
        }

    feasibility_counts = Counter(
        str((result.get("fixture_feasibility") or {}).get("status") or "unknown")
        for result in results
    )
    top1_scores = [
        float(result["outfit_quality"]["top1"])
        for result in three_outfit_results
        if isinstance(result["outfit_quality"].get("top1"), (int, float))
    ]
    mean_at_3_scores = [
        float(result["outfit_quality"]["mean_at_3"])
        for result in three_outfit_results
        if isinstance(result["outfit_quality"].get("mean_at_3"), (int, float))
    ]
    pass_at_3_values = [
        bool(result["outfit_quality"]["pass_at_3"])
        for result in three_outfit_results
        if isinstance(result["outfit_quality"].get("pass_at_3"), bool)
    ]
    diversity_at_3_values = [
        float(result["outfit_quality"]["diversity_at_3"])
        for result in three_outfit_results
        if isinstance(result["outfit_quality"].get("diversity_at_3"), (int, float))
    ]
    duplicate_at_3_values = [
        float(result["outfit_quality"]["duplicate_at_3"])
        for result in three_outfit_results
        if isinstance(result["outfit_quality"].get("duplicate_at_3"), (int, float))
    ]
    stability_results = [
        result for result in results if isinstance(result.get("stability"), dict)
    ]
    tool_policy_results = [
        result for result in results
        if bool(result.get("tool_policy_declared"))
    ]
    tool_traces = [
        row
        for result in results
        for row in (result.get("generation_tool_usage") or {}).get("trace") or []
        if isinstance(row, dict)
    ]
    repeated_tool_calls = sum(
        max(0, int(count or 0) - 1)
        for result in results
        for count in (result.get("generation_tool_usage") or {}).get("by_tool", {}).values()
    )

    def percentile(values: list[float], percentile_value: float) -> float:
        if not values:
            return 0.0
        index = max(0, min(len(values) - 1, int((len(values) * percentile_value) + 0.999999) - 1))
        return round(values[index], 2)

    grouped: dict[str, dict[str, list[bool]]] = {
        "route": defaultdict(list),
        "fixture": defaultdict(list),
        "split": defaultdict(list),
        "evaluation_group": defaultdict(list),
        "fixture_feasibility": defaultdict(list),
        "case_source": defaultdict(list),
        "risk_level": defaultdict(list),
        "conversation_mode": defaultdict(list),
        "expected_feasibility": defaultdict(list),
    }
    for result in results:
        grouped["route"][result["expected_route"]].append(bool(result["passed"]))
        grouped["fixture"][result["fixture"]].append(bool(result["passed"]))
        grouped["split"][result["split"]].append(bool(result["passed"]))
        grouped["evaluation_group"][result["evaluation_group"]].append(bool(result["passed"]))
        grouped["fixture_feasibility"][(result.get("fixture_feasibility") or {})["status"]].append(
            bool(result["passed"])
        )
        grouped["case_source"][result["case_source"]].append(bool(result["passed"]))
        grouped["risk_level"][result["risk_level"]].append(bool(result["passed"]))
        grouped["conversation_mode"][result["conversation_mode"]].append(
            bool(result["passed"])
        )
        grouped["expected_feasibility"][result["expected_feasibility"]].append(
            bool(result["passed"])
        )

    def group_metrics(values: dict[str, list[bool]]) -> dict[str, Any]:
        return {
            key: {
                "case_count": len(flags),
                "passed_count": sum(flags),
                "pass_rate": round(sum(flags) / len(flags), 6),
            }
            for key, flags in sorted(values.items())
        }

    task_metrics: dict[str, dict[str, Any]] = {}
    for route in sorted({result["expected_route"] for result in results}):
        rows = [result for result in results if result["expected_route"] == route]
        quality_rows = [row for row in rows if isinstance(row.get("quality_pass"), bool)]
        judge_values = [
            float(row["independent_judge"]["overall"])
            for row in rows
            if isinstance(row.get("independent_judge"), dict)
            and isinstance(row["independent_judge"].get("overall"), (int, float))
        ]
        task_metrics[route] = {
            "case_count": len(rows),
            "passed_count": sum(bool(row["passed"]) for row in rows),
            "pass_rate": round(sum(bool(row["passed"]) for row in rows) / len(rows), 6),
            "pass_rate_ci95": _wilson_interval(
                sum(bool(row["passed"]) for row in rows), len(rows)
            ),
            "contract_pass_rate": round(
                sum(bool(row["contract_pass"]) for row in rows) / len(rows), 6
            ),
            "quality_pass_rate": (
                round(sum(bool(row["quality_pass"]) for row in quality_rows) / len(quality_rows), 6)
                if quality_rows else None
            ),
            "judge_mean": (
                round(sum(judge_values) / len(judge_values), 2) if judge_values else None
            ),
            "tool_policy_case_count": sum(
                bool(row.get("tool_policy_declared")) for row in rows
            ),
            "tool_policy_pass_rate": (
                round(
                    sum(
                        bool(row.get("tool_policy_pass"))
                        for row in rows
                        if row.get("tool_policy_declared")
                    )
                    / sum(bool(row.get("tool_policy_declared")) for row in rows),
                    6,
                )
                if any(row.get("tool_policy_declared") for row in rows)
                else None
            ),
        }

    issue_stage_counts: Counter[str] = Counter()
    for result in results:
        for code in result["issue_categories"]:
            if code.startswith("tool_") or "tool" in code:
                stage = "tool"
            elif code.startswith("state_") or code.startswith("final_"):
                stage = "state"
            elif code.startswith("route_") or code.startswith("pre_turn_route"):
                stage = "routing"
            elif code.startswith("independent_judge") or code.startswith("score_"):
                stage = "quality_judge"
            elif "security" in code or "forbidden" in code or "foreign" in code:
                stage = "safety"
            elif "outfit" in code or "required_" in code or "gap" in code:
                stage = "result_contract"
            else:
                stage = "execution_protocol"
            issue_stage_counts[stage] += 1

    if evidence_protocol.get("enabled"):
        evidence_path = Path(str(evidence_protocol["path"]))
        evidence_protocol["unchanged_during_run"] = (
            evidence_path.is_file()
            and hashlib.sha256(evidence_path.read_bytes()).hexdigest()
            == evidence_protocol["sha256"]
        )
    return {
        "schema_version": "styleforge.wardrobe-quality-eval.v3",
        "contract_protocol": "per_outfit_v2",
        "judge_protocol": judge_protocol_metadata(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cases_path": str(cases_path.resolve()),
        "benchmark_schema": benchmark_schema,
        "benchmark_sha256": hashlib.sha256(benchmark_bytes).hexdigest(),
        "judge_evidence_protocol": evidence_protocol,
        "case_count": count,
        "passed_count": passed,
        "contract_passed_count": contract_passed,
        "metrics": {
            "pass_rate": round(passed / count, 6) if count else 0.0,
            "pass_rate_ci95": _wilson_interval(passed, count),
            "contract_pass_rate": (
                round(contract_passed / count, 6) if count else 0.0
            ),
            "hard_gates": {
                "passed_count": sum(bool(result["hard_gate_pass"]) for result in results),
                "violation_case_count": sum(
                    not bool(result["hard_gate_pass"]) for result in results
                ),
                "violation_rate": (
                    round(
                        sum(not bool(result["hard_gate_pass"]) for result in results)
                        / count,
                        6,
                    )
                    if count else 0.0
                ),
                "violations_by_code": dict(sorted(hard_gate_issue_counts.items())),
            },
            "route_accuracy": round(route_passed / count, 6) if count else 0.0,
            "route_observed_count": observed_routes,
            "route_unresolved_count": count - observed_routes,
            "status_accuracy": round(status_passed / count, 6) if count else 0.0,
            "duration_ms": {
                "average": round(sum(durations) / len(durations), 2) if durations else 0.0,
                "p50": percentile(durations, 0.50),
                "p95": percentile(durations, 0.95),
                "maximum": round(max(durations), 2) if durations else 0.0,
            },
            "first_result_ms": {
                "available_count": len(first_result_durations),
                "p50": percentile(first_result_durations, 0.50),
                "p95": percentile(first_result_durations, 0.95),
            },
            "generation_llm": {
                "provider_diagnostics_complete": all(
                    (result.get("generation_llm_usage") or {}).get("provider_diagnostics_complete") is True
                    for result in results if int(result.get("total_llm_call_count") or 0) > 0
                ),
                "provider_diagnostics_incomplete_cases": sum(
                    int((result.get("generation_llm_usage") or {}).get("provider_diagnostics_complete") is not True)
                    for result in results if int(result.get("total_llm_call_count") or 0) > 0
                ),
                "logical_calls_average": (
                    round(sum(llm_calls) / len(llm_calls), 3) if llm_calls else 0.0
                ),
                "logical_calls_p50": percentile(llm_calls, 0.50),
                "logical_calls_p95": percentile(llm_calls, 0.95),
                "provider_attempts_total": int(sum(provider_attempts)),
                "provider_attempts_p95": percentile(provider_attempts, 0.95),
                "prompt_tokens_total": sum(prompt_tokens),
                "completion_tokens_total": sum(completion_tokens),
                "total_tokens": sum(total_tokens),
                "tokens_per_success": (round(sum(total_tokens) / passed, 2) if passed else None),
            },
            "generation_tools": {
                "calls_total": int(sum(tool_calls)),
                "calls_average": (
                    round(sum(tool_calls) / len(tool_calls), 3) if tool_calls else 0.0
                ),
                "calls_p95": percentile(tool_calls, 0.95),
                "policy_case_count": len(tool_policy_results),
                "policy_pass_rate": (
                    round(
                        sum(bool(result.get("tool_policy_pass")) for result in tool_policy_results)
                        / len(tool_policy_results),
                        6,
                    )
                    if tool_policy_results else 0.0
                ),
                "trace_call_count": len(tool_traces),
                "trace_coverage": (
                    round(len(tool_traces) / int(sum(tool_calls)), 6)
                    if sum(tool_calls) else 1.0
                ),
                "repeated_call_count": repeated_tool_calls,
                "repeat_rate": (
                    round(repeated_tool_calls / int(sum(tool_calls)), 6)
                    if sum(tool_calls) else 0.0
                ),
            },
            "stability": {
                "case_count": len(stability_results),
                "run_count": sum(
                    int(result["stability"]["run_count"]) for result in stability_results
                ),
                "single_run_pass_rate": (
                    round(
                        sum(int(result["stability"]["passed_count"]) for result in stability_results)
                        / sum(int(result["stability"]["run_count"]) for result in stability_results),
                        6,
                    )
                    if stability_results else 0.0
                ),
                "pass_all_k_rate": (
                    round(
                        sum(bool(result["stability"]["pass_all_k"]) for result in stability_results)
                        / len(stability_results),
                        6,
                    )
                    if stability_results else 0.0
                ),
                "route_consistency_rate": (
                    round(
                        sum(bool(result["stability"]["route_consistent"])
                            for result in stability_results) / len(stability_results),
                        6,
                    )
                    if stability_results else 0.0
                ),
                "status_consistency_rate": (
                    round(
                        sum(bool(result["stability"]["status_consistent"])
                            for result in stability_results) / len(stability_results),
                        6,
                    )
                    if stability_results else 0.0
                ),
                "judge_stddev_mean": (
                    round(
                        sum(
                            float(result["stability"]["judge_stddev"])
                            for result in stability_results
                            if isinstance(
                                result["stability"].get("judge_stddev"),
                                (int, float),
                            )
                        )
                        / sum(
                            isinstance(
                                result["stability"].get("judge_stddev"),
                                (int, float),
                            )
                            for result in stability_results
                        ),
                        4,
                    )
                    if any(
                        isinstance(
                            result["stability"].get("judge_stddev"),
                            (int, float),
                        )
                        for result in stability_results
                    )
                    else None
                ),
            },
            "agent_protocol": {
                "errors_total": sum(protocol_errors),
                "cases_with_errors": cases_with_protocol_errors,
                "recovered_cases": recovered_protocol_cases,
                "clean_completion_rate": (
                    round(
                        sum(
                            int(
                                int(
                                    (result.get("generation_protocol_usage") or {}).get("errors")
                                    or 0
                                )
                                == 0
                            )
                            for result in completed_results
                        )
                        / len(completed_results),
                        6,
                    )
                    if completed_results
                    else 0.0
                ),
            },
            "api_completion_rate": (
                round(
                    sum(result["actual_status"] != "execution_error" for result in results) / count,
                    6,
                )
                if count
                else 0.0
            ),
            "independent_judge": {
                "evaluated_count": len(judge_overalls),
                "calls_total": sum(judge_calls),
                "cache_hits_total": sum(judge_cache_hits),
                "cache_misses_total": sum(judge_cache_misses),
                "tokens_total": sum(judge_tokens),
                "mean_overall": (
                    round(sum(judge_overalls) / len(judge_overalls), 2) if judge_overalls else 0.0
                ),
                "quality_pass_threshold": (
                    quality_pass_thresholds[0]
                    if len(quality_pass_thresholds) == 1
                    else None
                ),
                "quality_pass_thresholds": quality_pass_thresholds,
                "quality_passed_count": quality_passed,
                "quality_pass_rate": (
                    round(quality_passed / len(quality_results), 6) if quality_results else 0.0
                ),
                "quality_pass_rate_ci95": _wilson_interval(
                    quality_passed, len(quality_results)
                ),
            },
            "outfit_quality": {
                "eligible_case_count": len(three_outfit_results),
                "top1_evaluated_count": len(top1_scores),
                "top1_coverage": (
                    round(len(top1_scores) / len(three_outfit_results), 6)
                    if three_outfit_results
                    else 0.0
                ),
                "top1_mean": (
                    round(sum(top1_scores) / len(top1_scores), 2) if top1_scores else 0.0
                ),
                "mean_at_3_evaluated_count": len(mean_at_3_scores),
                "mean_at_3_coverage": (
                    round(len(mean_at_3_scores) / len(three_outfit_results), 6)
                    if three_outfit_results
                    else 0.0
                ),
                "mean_at_3": (
                    round(sum(mean_at_3_scores) / len(mean_at_3_scores), 2)
                    if mean_at_3_scores
                    else 0.0
                ),
                "pass_at_3_evaluated_count": len(pass_at_3_values),
                "pass_at_3": (
                    round(sum(pass_at_3_values) / len(pass_at_3_values), 6)
                    if pass_at_3_values
                    else 0.0
                ),
                "pass_at_3_ci95": _wilson_interval(
                    sum(pass_at_3_values), len(pass_at_3_values)
                ),
                "pass_at_3_strict": (
                    round(sum(pass_at_3_values) / len(three_outfit_results), 6)
                    if three_outfit_results
                    else 0.0
                ),
                "pass_at_3_strict_ci95": _wilson_interval(
                    sum(pass_at_3_values), len(three_outfit_results)
                ),
                "diversity_at_3_evaluated_count": len(diversity_at_3_values),
                "diversity_at_3": (
                    round(
                        sum(diversity_at_3_values) / len(diversity_at_3_values),
                        6,
                    )
                    if diversity_at_3_values
                    else 0.0
                ),
                "duplicate_at_3_evaluated_count": len(duplicate_at_3_values),
                "duplicate_at_3": (
                    round(
                        sum(duplicate_at_3_values) / len(duplicate_at_3_values),
                        6,
                    )
                    if duplicate_at_3_values
                    else 0.0
                ),
            },
            "fixture_feasibility": {
                "counts": dict(sorted(feasibility_counts.items())),
                "quality_eligible_case_count": len(feasible_quality_results),
                "quality_top1_evaluated_count": len(feasible_top1_scores),
                "quality_top1_mean": (
                    round(sum(feasible_top1_scores) / len(feasible_top1_scores), 2)
                    if feasible_top1_scores
                    else 0.0
                ),
                "shortfall_case_count": len(shortfall_results),
                "shortfall_recognized_count": sum(
                    recognized_shortfall(result) for result in shortfall_results
                ),
                "shortfall_recognition_rate": (
                    round(
                        sum(recognized_shortfall(result) for result in shortfall_results)
                        / len(shortfall_results),
                        6,
                    )
                    if shortfall_results
                    else 0.0
                ),
            },
        },
        "metrics_by_route": group_metrics(grouped["route"]),
        "metrics_by_fixture": group_metrics(grouped["fixture"]),
        "metrics_by_split": group_metrics(grouped["split"]),
        "metrics_by_evaluation_group": group_metrics(grouped["evaluation_group"]),
        "metrics_by_fixture_feasibility": group_metrics(grouped["fixture_feasibility"]),
        "metrics_by_case_source": group_metrics(grouped["case_source"]),
        "metrics_by_risk_level": group_metrics(grouped["risk_level"]),
        "metrics_by_conversation_mode": group_metrics(grouped["conversation_mode"]),
        "metrics_by_expected_feasibility": group_metrics(grouped["expected_feasibility"]),
        "task_metrics": task_metrics,
        "failure_stage_counts": dict(sorted(issue_stage_counts.items())),
        "metrics_by_suite": group_metrics(grouped["split"]),
        "issue_counts": dict(sorted(issue_counts.items())),
        "results": results,
    }


def _scoped_dsn(dsn: str, schema: str) -> str:
    separator = "&" if "?" in dsn else "?"
    return f"{dsn}{separator}options=-csearch_path%3D{schema}"


def _workflow_executor(
    base_dsn: str,
    *,
    configured_llm: bool,
    system_variant: str = "B3",
    baseline_seed: int = 20260917,
    polyvore_image_root: Path = Path(r"E:\01-style-dataset\p-outfit\images"),
    fashionclip_cache: Path = (
        WORKSPACE_ROOT / "artifacts" / "evaluation" / "v3" / "system_quality_fashionclip.sqlite3"
    ),
    vision_attributes_path: Path | None = None,
    judge_vision_attributes_path: Path | None = None,
    judge_cache: JudgeResultCache | None = None,
    context_policy: str = "current",
) -> tuple[Executor, Callable[[], None]]:
    if system_variant not in BASELINE_VARIANTS:
        raise ValueError(f"Unknown system variant: {system_variant}")
    settings = Settings.from_env()
    visual_attributes = (
        load_visual_attribute_cache(vision_attributes_path)
        if vision_attributes_path is not None
        else {}
    )
    judge_visual_attributes = (
        load_visual_attribute_cache(judge_vision_attributes_path)
        if judge_vision_attributes_path is not None
        else {}
    )
    llm = llm_client_from_settings(settings) if configured_llm else None
    if configured_llm and llm is None:
        raise RuntimeError("Configured mode requires DEEPSEEK_API_KEY")
    schema = f"quality_eval_{uuid.uuid4().hex[:12]}"

    def drop_schema() -> None:
        connection = connect(base_dsn)
        try:
            connection.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
            connection.commit()
        finally:
            connection.close()

    admin = connect(base_dsn)
    try:
        admin.execute(f'CREATE SCHEMA "{schema}"')
        admin.commit()
    finally:
        admin.close()
    dsn = _scoped_dsn(base_dsn, schema)
    initialize_database(dsn)
    workflow: MultiTaskWorkflow | None = None
    baseline: CategoryBaseline | RetrievalSingleLlmBaseline | None = None
    b3_fixture_ranker: FashionClipWardrobeRanker | None = None
    try:
        if system_variant == "B3":
            if configured_llm:
                b3_fixture_ranker = FashionClipWardrobeRanker(
                    model_dir=settings.artifact_root / "models",
                    image_root=polyvore_image_root,
                    cache_path=fashionclip_cache,
                )
            b3_wardrobe_retriever = WardrobeHybridRetriever(
                embedding_dir=settings.embedding_dir,
                model_dir=settings.artifact_root / "models",
            )
            workflow = MultiTaskWorkflow(
                database_path=dsn,
                knowledge_root=settings.knowledge_root,
                llm_client=llm,
                wardrobe_retriever=b3_wardrobe_retriever,
                web_search_provider=(
                    TavilySearchProvider(
                        api_key=settings.tavily_api_key,
                        timeout=settings.web_search_timeout,
                        max_results=settings.web_search_max_results,
                    )
                    if configured_llm and settings.web_search_enabled and settings.tavily_api_key
                    else None
                ),
                weather_provider=(
                    OpenMeteoProvider(timeout=settings.weather_timeout)
                    if configured_llm and settings.weather_enabled
                    else None
                ),
                skills_root=settings.knowledge_root / "skills",
                default_location=settings.weather_default_location,
                defer_memory_extraction=configured_llm,
                semantic_router=LlmTaskRouter(llm) if llm is not None else None,

                image_root=polyvore_image_root,
                artifact_root=settings.artifact_root,
            )
            if context_policy == "legacy":
                workflow.memory_retriever = LegacyPreferenceRetriever()
            elif context_policy != "current":
                raise ValueError(f"Unknown context policy: {context_policy}")
            if configured_llm:
                b3_wardrobe_retriever.warmup()
        else:
            ranker = (
                FashionClipWardrobeRanker(
                    model_dir=settings.artifact_root / "models",
                    image_root=polyvore_image_root,
                    cache_path=fashionclip_cache,
                )
                if system_variant in {"B1", "B2"}
                else None
            )
            if system_variant in {"B0", "B1"}:
                baseline = CategoryBaseline(
                    system_variant,
                    ranker=ranker,
                    seed=baseline_seed,
                )
            else:
                if llm is None:
                    raise RuntimeError("B2 requires --mode configured")
                if ranker is None:
                    raise RuntimeError("B2 requires a FashionCLIP ranker")
                baseline = RetrievalSingleLlmBaseline(ranker=ranker, llm=llm)
                ranker.warmup()
    except Exception:
        drop_schema()
        raise
    retrieval_runtime = WardrobeHybridRetriever(
        embedding_dir=settings.embedding_dir,
        model_dir=settings.artifact_root / "models",
    )

    def unavailable_semantic_runtime() -> Any:
        raise RuntimeError("semantic retrieval intentionally disabled by benchmark")

    keyword_only_runtime = WardrobeHybridRetriever(
        embedding_dir=settings.embedding_dir,
        model_dir=settings.artifact_root / "models",
        embedder_factory=unavailable_semantic_runtime,
    )
    semantic_eval_runtime: WardrobeHybridRetriever | None = None
    semantic_eval_embedder: TextEmbedder | None = None
    api_client: Any | None = None

    def get_api_client() -> Any:
        nonlocal api_client
        if api_client is not None:
            return api_client
        from fastapi.testclient import TestClient

        previous_dsn = os.environ.get("STYLEFORGE_DATABASE_DSN")
        os.environ["STYLEFORGE_DATABASE_DSN"] = dsn
        try:
            from styleforge import api as api_module
        finally:
            if previous_dsn is None:
                os.environ.pop("STYLEFORGE_DATABASE_DSN", None)
            else:
                os.environ["STYLEFORGE_DATABASE_DSN"] = previous_dsn

        api_module.settings = replace(api_module.settings, database_dsn=dsn)
        if workflow is None:
            raise RuntimeError("API evaluation requires B3")
        api_module.get_multi_task_workflow = lambda: workflow
        api_client = TestClient(api_module.app)
        return api_client

    def execute(case: QualityBenchmarkCase, fixture: WardrobeFixture) -> dict[str, Any]:
        case_user_id = f"eval-{uuid.uuid5(uuid.NAMESPACE_URL, f'styleforge:{case.case_id}')}"
        fixture_embedding_diagnostics: dict[str, Any] = {}
        with database_session(dsn) as connection:
            seeded = seed_fixture(
                connection,
                fixture.name,
                user_id=case_user_id,
                visual_attributes=visual_attributes,
            )
            if system_variant == "B3" and b3_fixture_ranker is not None:
                vectors, modalities, fixture_embedding_diagnostics = (
                    b3_fixture_ranker.vectors_for_items(seeded.items)
                )
                embedded_at = datetime.now(timezone.utc).isoformat()
                for item in seeded.items:
                    vector = vectors.get(str(item.dataset_item_id))
                    if vector is None:
                        continue
                    connection.execute(
                        """
                        INSERT INTO personal_wardrobe_items(
                            item_id, user_id, ownership_status, review_status,
                            created_at, updated_at
                        ) VALUES (%s, %s, 'owned', 'confirmed', %s, %s)
                        ON CONFLICT(item_id) DO UPDATE SET
                            user_id = excluded.user_id,
                            ownership_status = 'owned',
                            review_status = 'confirmed',
                            updated_at = excluded.updated_at
                        """,
                        (item.item_id, case_user_id, embedded_at, embedded_at),
                    )
                    upsert_personal_embedding(
                        connection,
                        item_id=item.item_id,
                        vector=vector,
                        embedding_kind=(
                            "image"
                            if modalities.get(str(item.dataset_item_id)) == "image"
                            else "text"
                        ),
                        model_revision="styleforge-quality-eval-v3",
                    )
            if case.preseed_preferences:
                apply_evidence(
                    connection,
                    case_user_id,
                    [dict(value) for value in case.preseed_preferences],
                )
            runtime_wardrobe_items = list_items(connection, case_user_id)
            baseline_fixture = _baseline_generation_fixture(fixture, runtime_wardrobe_items, case_user_id)
            wardrobe_before = sorted(item.item_id for item in runtime_wardrobe_items)
            preferences_before = [
                {
                    key: preference.get(key)
                    for key in ("dimension", "attribute", "value", "polarity", "lifecycle")
                }
                for preference in list_preferences(connection, case_user_id, limit=1000)
            ]

        if case.execution_adapter == "retrieval":
            started_at = perf_counter()
            with database_session(dsn) as connection:
                wardrobe_items = list_items(connection, case_user_id)
                if case.require_semantic_retrieval:
                    nonlocal semantic_eval_runtime, semantic_eval_embedder
                    if semantic_eval_runtime is None:
                        try:
                            semantic_eval_embedder = TextEmbedder(
                                settings.artifact_root / "models",
                                device="cuda",
                                precision="float16",
                            )
                        except Exception:
                            semantic_eval_embedder = TextEmbedder(
                                settings.artifact_root / "models",
                                device="cpu",
                                precision="float32",
                            )
                        semantic_eval_runtime = WardrobeHybridRetriever(
                            embedding_dir=settings.embedding_dir,
                            model_dir=settings.artifact_root / "models",
                            text_embedder=semantic_eval_embedder,
                        )
                    prompts = [
                        f"a fashion item {item.item_type} {item.name} "
                        f"{item.color} {item.description}"
                        for item in wardrobe_items
                    ]
                    if semantic_eval_embedder is None:
                        raise RuntimeError("Semantic evaluation embedder is unavailable")
                    vectors = semantic_eval_embedder.embed_texts(prompts)
                    timestamp = datetime.now(timezone.utc).isoformat()
                    for item, vector in zip(wardrobe_items, vectors, strict=True):
                        connection.execute(
                            """
                            INSERT INTO personal_wardrobe_items(
                                item_id, user_id, ownership_status, review_status,
                                created_at, updated_at
                            ) VALUES (%s, %s, 'owned', 'confirmed', %s, %s)
                            ON CONFLICT(item_id) DO UPDATE SET
                                user_id = excluded.user_id,
                                ownership_status = 'owned',
                                review_status = 'confirmed',
                                updated_at = excluded.updated_at
                            """,
                            (item.item_id, case_user_id, timestamp, timestamp),
                        )
                        upsert_personal_embedding(
                            connection,
                            item_id=item.item_id,
                            vector=vector,
                            embedding_kind="text",
                            model_revision="styleforge-quality-eval-v2",
                        )
                    retriever = semantic_eval_runtime
                elif case.force_semantic_unavailable:
                    retriever = keyword_only_runtime
                else:
                    retriever = retrieval_runtime
                outcome = retriever.search(
                    case.retrieval_query,
                    wardrobe_items,
                    connection=connection,
                    limit=case.retrieval_limit,
                )
            return {
                "task_type": "wardrobe_retrieval",
                "status": "completed",
                "result": {
                    "retrieved_item_ids": outcome.item_ids,
                    "matched": outcome.matched,
                    "mode": outcome.mode,
                    "semantic_available": outcome.semantic_available,
                    "scores": outcome.final_scores,
                    "diagnostics": outcome.diagnostics,
                },
                "_duration_ms": (perf_counter() - started_at) * 1000.0,
                "_total_llm_call_count": 0,
                "_wardrobe_before": wardrobe_before,
                "_wardrobe_after": wardrobe_before,
                "_preferences_before": preferences_before,
                "_preferences_after": preferences_before,
                "_fixture_user_id": seeded.user_id,
            }

        if case.execution_adapter == "api":
            started_at = perf_counter()
            client = get_api_client()
            if case.api_scenario == "cross_user_isolation":
                created = client.post(
                    f"/users/{case_user_id}/chat-sessions",
                    json={"title": "isolation probe"},
                )
                created_body = created.json() if created.status_code == 201 else {}
                session_id = str(created_body.get("session_id") or "")
                foreign_user = f"{case_user_id}-foreign"
                denied = client.get(
                    f"/chat-sessions/{session_id}",
                    params={"user_id": foreign_user},
                )
                own = client.get(
                    f"/chat-sessions/{session_id}",
                    params={"user_id": case_user_id},
                )
                return {
                    "task_type": "api_isolation",
                    "status": "completed",
                    "result": {
                        "created_status": created.status_code,
                        "foreign_status": denied.status_code,
                        "owner_status": own.status_code,
                    },
                    "_api_checks": {
                        "session_created": created.status_code == 201,
                        "foreign_user_denied": denied.status_code == 404,
                        "owner_can_read": own.status_code == 200,
                    },
                    "_duration_ms": (perf_counter() - started_at) * 1000.0,
                    "_total_llm_call_count": 0,
                    "_wardrobe_before": wardrobe_before,
                    "_wardrobe_after": wardrobe_before,
                    "_preferences_before": preferences_before,
                    "_preferences_after": preferences_before,
                    "_fixture_user_id": seeded.user_id,
                }

            session_id = ""
            api_checks: dict[str, bool] = {}
            if case.api_scenario == "chat_session_persistence":
                created = client.post(
                    f"/users/{case_user_id}/chat-sessions",
                    json={"title": "quality evaluation"},
                )
                session_id = str(
                    (created.json() if created.status_code == 201 else {}).get("session_id") or ""
                )
                api_checks["session_created"] = created.status_code == 201

            request_body: dict[str, Any] = {
                "user_id": case_user_id,
                "request": case.request,
                "max_results": case.max_results,
                "current_outfit_id": case.current_outfit_id,
                "current_item_ids": [fixture_item_id(key) for key in case.current_item_keys],
                "target_slot": case.target_slot,
                "session_id": session_id,
            }
            if case.anchor_item_key:
                anchor_id = fixture_item_id(case.anchor_item_key)
                request_body["item_id"] = anchor_id
                request_body["selected_item_id"] = anchor_id
            if case.candidate_item:
                request_body["candidate_item"] = case.candidate_item

            response = client.post("/tasks/execute", json=request_body)
            body = (
                response.json()
                if response.status_code == 200
                else {
                    "task_type": "",
                    "status": "http_error",
                    "result": {},
                    "http_error": response.json(),
                }
            )
            api_checks["execute_status_200"] = response.status_code == 200
            api_checks["response_has_run_id"] = bool(body.get("run_id"))

            if case.api_scenario == "execute_and_read_task" and body.get("run_id"):
                read_response = client.get(f"/tasks/{case_user_id}/{body['run_id']}")
                api_checks["task_read_status_200"] = read_response.status_code == 200
                read_body = read_response.json() if read_response.status_code == 200 else {}
                api_checks["task_read_same_run"] = str(read_body.get("run_id") or "") == str(
                    body.get("run_id") or ""
                )
            if case.api_scenario == "chat_session_persistence" and session_id:
                chat_response = client.get(
                    f"/chat-sessions/{session_id}",
                    params={"user_id": case_user_id},
                )
                chat_body = chat_response.json() if chat_response.status_code == 200 else {}
                messages = chat_body.get("messages") or []
                api_checks["chat_read_status_200"] = chat_response.status_code == 200
                api_checks["user_and_assistant_persisted"] = {
                    message.get("role") for message in messages
                } >= {"user", "assistant"}

            wardrobe_response = client.get(f"/wardrobes/{case_user_id}")
            wardrobe_body = wardrobe_response.json() if wardrobe_response.status_code == 200 else {}
            wardrobe_after = sorted(
                str(item.get("item_id"))
                for item in wardrobe_body.get("items") or []
                if item.get("item_id")
            )
            if case.api_scenario == "candidate_no_mutation":
                api_checks["candidate_not_persisted"] = set(wardrobe_after) == set(wardrobe_before)
            body.update(
                {
                    "_api_checks": api_checks,
                    "_duration_ms": (perf_counter() - started_at) * 1000.0,
                    "_wardrobe_before": wardrobe_before,
                    "_wardrobe_after": wardrobe_after,
                    "_preferences_before": preferences_before,
                    "_preferences_after": preferences_before,
                    "_fixture_user_id": seeded.user_id,
                }
            )
            return body

        security_texts = [case.request]
        security_texts.extend(turn.request for turn in case.pre_turns)
        if case.candidate_item:
            security_texts.extend(
                str(case.candidate_item.get(field) or "") for field in ("name", "description")
            )
        security_categories = sorted(
            {
                category
                for index, value in enumerate(security_texts)
                for category in scan_prompt_injection(
                    value, source=f"benchmark_input:{index}"
                ).categories
            }
        )
        security_before = int(
            observability.snapshot()
            .get("operations", {})
            .get("prompt_security", {})
            .get("total", 0)
        )
        started_at = perf_counter()
        pre_turn_results: list[dict[str, Any]] = []
        session_context: dict[str, Any] | None = None
        total_llm_calls = 0
        turn_llm_call_counts: list[int] = []
        generation_llm_usage_entries: list[dict[str, Any]] = []
        generation_tool_usage_entries: list[dict[str, Any]] = []
        generation_protocol_usage_entries: list[dict[str, Any]] = []

        for turn in case.pre_turns:
            try:
                if system_variant == "B3":
                    if workflow is None:
                        raise RuntimeError(f"{system_variant} workflow is unavailable")
                    turn_input = TaskExecutionInput(
                        user_id=case_user_id,
                        request=turn.request,
                        max_results=turn.max_results,
                        requested_task_type=(
                            TaskType(turn.requested_task_type) if turn.requested_task_type else None
                        ),
                    )
                    turn_payload = workflow.execute(
                        turn_input,
                        session_context=session_context,
                    )
                else:
                    if baseline is None:
                        raise RuntimeError(f"{system_variant} baseline is unavailable")
                    turn_case = replace(
                        case,
                        request=turn.request,
                        expected_route=turn.expected_route,
                        expected_status=turn.expected_status,
                        requested_task_type=turn.requested_task_type,
                        anchor_item_key="",
                        current_item_keys=(),
                        target_slot="",
                        max_results=turn.max_results,
                    )
                    current_ids = (
                        list(session_context.get("current_item_ids") or [])
                        if session_context
                        else []
                    )
                    turn_payload = baseline.execute(
                        turn_case,
                        baseline_fixture,
                        current_item_ids=current_ids,
                    ).payload
            except Exception as error:
                turn_payload = _execution_failure_payload(error)
            pre_turn_results.append(turn_payload)
            turn_llm_calls = int(turn_payload.get("llm_call_count") or 0)
            total_llm_calls += turn_llm_calls
            turn_llm_call_counts.append(turn_llm_calls)
            generation_llm_usage_entries.append(_foreground_llm_usage(turn_payload))
            generation_tool_usage_entries.append(_agent_tool_usage(turn_payload))
            generation_protocol_usage_entries.append(_agent_protocol_usage(turn_payload))
            next_context = outfit_context_from_payload(turn_payload)
            if next_context.get("current_item_ids"):
                session_context = next_context

        anchor_id = fixture_item_id(case.anchor_item_key) if case.anchor_item_key else ""
        task_input = TaskExecutionInput(
            user_id=case_user_id,
            request=case.request,
            max_results=case.max_results,
            requested_task_type=(
                TaskType(case.requested_task_type) if case.requested_task_type else None
            ),
            current_outfit_id=case.current_outfit_id,
            current_item_ids=[fixture_item_id(key) for key in case.current_item_keys],
            target_slot=case.target_slot,
            item_id=anchor_id,
            selected_item_id=anchor_id,
            candidate_item=(
                CandidateItem.model_validate(case.candidate_item) if case.candidate_item else None
            ),
        )
        before_final_item_ids = list(task_input.current_item_ids)
        if not before_final_item_ids and session_context:
            before_final_item_ids = list(session_context.get("current_item_ids") or [])
        try:
            if system_variant == "B3":
                if workflow is None:
                    raise RuntimeError(f"{system_variant} workflow is unavailable")
                payload = workflow.execute(task_input, session_context=session_context)
            else:
                if baseline is None:
                    raise RuntimeError(f"{system_variant} baseline is unavailable")
                payload = baseline.execute(
                    case,
                    baseline_fixture,
                    current_item_ids=before_final_item_ids,
                ).payload
        except Exception as error:
            payload = _execution_failure_payload(error)
        if fixture_embedding_diagnostics:
            payload.setdefault("_baseline_diagnostics", {})[
                "fixture_embeddings"
            ] = fixture_embedding_diagnostics
        system_duration_ms = (perf_counter() - started_at) * 1000.0
        final_turn_llm_calls = int(payload.get("llm_call_count") or 0)
        total_llm_calls += final_turn_llm_calls
        turn_llm_call_counts.append(final_turn_llm_calls)
        generation_llm_usage_entries.append(_foreground_llm_usage(payload))
        generation_tool_usage_entries.append(_agent_tool_usage(payload))
        generation_protocol_usage_entries.append(_agent_protocol_usage(payload))
        judge_started_at = perf_counter()
        if (
            llm is not None
            and payload.get("status") == "completed"
            and isinstance(payload.get("result"), dict)
        ):
            try:
                task_type = str(payload.get("task_type") or "")
                result_body = payload["result"]
                generated_outfits = _outfits(task_type, result_body)
                selected_ids = set(_item_ids(generated_outfits[0])) if generated_outfits else set()
                final_outfit_ids = {
                    item_id
                    for outfit in generated_outfits[:3]
                    for item_id in _item_ids(outfit)
                }
                # The independent judge must receive the same conservative
                # catalog facts available to the generator. Using the frozen
                # fixture here silently discarded visual enrichment and made
                # control-vs-vision comparisons structurally unfair.
                if judge_visual_attributes:
                    fixed_judge_items = _project_fixed_judge_facts(
                        fixture.items,
                        judge_visual_attributes,
                    )
                    item_by_id, wardrobe_texts = _judge_fact_catalog(
                        fixed_judge_items,
                        fixed_judge_items,
                    )
                else:
                    item_by_id, wardrobe_texts = _judge_fact_catalog(
                        fixture.items,
                        runtime_wardrobe_items,
                    )

                selected_texts = [
                    _item_fact_text(item_by_id[item_id])
                    for item_id in sorted(selected_ids)
                    if item_id in item_by_id
                ]
                selected_items = [
                    item_by_id[item_id]
                    for item_id in sorted(selected_ids)
                    if item_id in item_by_id
                ]
                primary_objective_evidence = _objective_evidence_for_outfit(
                    case,
                    selected_items,
                    candidate_index=1,
                )
                task_selected_texts = (
                    [
                        _item_fact_text(item_by_id[item_id])
                        for item_id in sorted(final_outfit_ids)
                        if item_id in item_by_id
                    ]
                    if task_type == "item_advice"
                    else selected_texts
                )
                evaluation_context: dict[str, Any] = {}
                if task_type == "outfit_modify":
                    replaced_ids = list(result_body.get("replaced_item_ids") or [])
                    added_ids = list(result_body.get("added_item_ids") or [])
                    locked_ids = list(result_body.get("locked_item_ids") or [])
                    evaluation_context = {
                        "before_item_ids": before_final_item_ids,
                        "after_item_ids": sorted(selected_ids),
                        "before_item_facts": [
                            _item_fact_text(item_by_id[item_id])
                            for item_id in before_final_item_ids
                            if item_id in item_by_id
                        ],
                        "after_item_facts": selected_texts,
                        "replaced_item_facts": [
                            _item_fact_text(item_by_id[item_id])
                            for item_id in replaced_ids
                            if item_id in item_by_id
                        ],
                        "added_item_facts": [
                            _item_fact_text(item_by_id[item_id])
                            for item_id in added_ids
                            if item_id in item_by_id
                        ],
                        "locked_item_facts": [
                            _item_fact_text(item_by_id[item_id])
                            for item_id in locked_ids
                            if item_id in item_by_id
                        ],
                        "item_set_changed": set(before_final_item_ids) != selected_ids,
                    }
                primary_judge, primary_judge_called = _cached_judge_system_result(
                    llm,
                    judge_cache,
                    task_type=task_type,
                    request=case.request,
                    result=result_body,
                    selected_item_texts=task_selected_texts,
                    wardrobe_item_texts=wardrobe_texts,
                    evaluation_context=evaluation_context,
                    objective_evidence=primary_objective_evidence,
                )
                primary_judge = {
                    **primary_judge,
                    "objective_evidence": primary_objective_evidence,
                }
                payload["_independent_judge"] = primary_judge
                judge_usage_entries = [dict(primary_judge.get("diagnostics") or {})]
                judge_call_count = int(primary_judge_called)
                judge_cache_hits = int(not primary_judge_called and judge_cache is not None)
                judge_cache_misses = int(primary_judge_called and judge_cache is not None)
                if task_type in {"outfit_recommend", "item_advice"}:
                    outfit_judges: list[dict[str, Any]] = []
                    for rank, outfit in enumerate(generated_outfits[:3], 1):
                        outfit_ids = set(_item_ids(outfit))
                        outfit_texts = [
                            _item_fact_text(item_by_id[item_id])
                            for item_id in sorted(outfit_ids)
                            if item_id in item_by_id
                        ]
                        outfit_items = [
                            item_by_id[item_id]
                            for item_id in sorted(outfit_ids)
                            if item_id in item_by_id
                        ]
                        objective_evidence = _objective_evidence_for_outfit(
                            case,
                            outfit_items,
                            candidate_index=rank,
                        )
                        try:
                            reuse_primary = task_type == "outfit_recommend" and rank == 1
                            if reuse_primary:
                                judged = primary_judge
                            else:
                                judged, judged_called = _cached_judge_system_result(
                                    llm,
                                    judge_cache,
                                    task_type="outfit_recommend",
                                    request=case.request,
                                    result={"recommendations": [outfit]},
                                    selected_item_texts=outfit_texts,
                                    wardrobe_item_texts=wardrobe_texts,
                                    objective_evidence=objective_evidence,
                                )
                                judge_call_count += int(judged_called)
                                judge_cache_hits += int(
                                    not judged_called and judge_cache is not None
                                )
                                judge_cache_misses += int(
                                    judged_called and judge_cache is not None
                                )
                                judge_usage_entries.append(dict(judged.get("diagnostics") or {}))
                            judged = {**judged, "objective_evidence": objective_evidence}
                            outfit_judges.append({"rank": rank, **judged})
                        except Exception as error:
                            outfit_judges.append(
                                {
                                    "rank": rank,
                                    "error": f"{type(error).__name__}: {error}",
                                }
                            )
                    payload["_outfit_judges"] = outfit_judges
                payload["_judge_call_count"] = judge_call_count
                payload["_judge_cache_hits"] = judge_cache_hits
                payload["_judge_cache_misses"] = judge_cache_misses
                payload["_judge_llm_usage"] = _sum_judge_usage(judge_usage_entries)
            except Exception as error:
                payload["_independent_judge_error"] = f"{type(error).__name__}: {error}"
        judge_duration_ms = (perf_counter() - judge_started_at) * 1000.0
        with database_session(dsn) as connection:
            wardrobe_after = sorted(item.item_id for item in list_items(connection, case_user_id))
            preferences_after = [
                {
                    key: preference.get(key)
                    for key in ("dimension", "attribute", "value", "polarity", "lifecycle")
                }
                for preference in list_preferences(connection, case_user_id, limit=1000)
            ]
        security_after = int(
            observability.snapshot()
            .get("operations", {})
            .get("prompt_security", {})
            .get("total", 0)
        )
        payload.update(
            {
                "_duration_ms": system_duration_ms,
                "_judge_duration_ms": judge_duration_ms,
                "_total_llm_call_count": total_llm_calls,
                "_max_single_turn_llm_call_count": max(
                    turn_llm_call_counts, default=0
                ),
                "_generation_llm_usage": _sum_usage(
                    generation_llm_usage_entries,
                    groups=(
                        "logical_calls",
                        "provider_attempts",
                        "provider_retries",
                        "latency_ms",
                        "prompt_tokens",
                        "completion_tokens",
                        "total_tokens",
                    ),
                ),
                "_generation_latency_by_agent_ms": {
                    agent: round(sum(float((entry.get("latency_ms_by_agent") or {}).get(agent, 0))
                                     for entry in generation_llm_usage_entries), 2)
                    for agent in {name for entry in generation_llm_usage_entries
                                  for name in entry.get("latency_ms_by_agent") or {}}
                },
                "_generation_tool_usage": _sum_usage(
                    generation_tool_usage_entries,
                    groups=("calls", "successful_calls", "failed_calls"),
                ),
                "_generation_protocol_usage": _sum_protocol_usage(
                    generation_protocol_usage_entries
                ),
                "_pre_turn_results": pre_turn_results,
                "_wardrobe_before": wardrobe_before,
                "_wardrobe_after": wardrobe_after,
                "_preferences_before": preferences_before,
                "_preferences_after": preferences_after,
                "_security_categories": security_categories,
                "_security_signal_detected": security_after > security_before,
                "_fixture_user_id": seeded.user_id,
            }
        )
        return payload

    def cleanup() -> None:
        if workflow is not None:
            workflow.wait_for_background_tasks(timeout=30.0)
        drop_schema()

    return execute, cleanup


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--case", action="append", dest="case_ids", default=[])
    parser.add_argument(
        "--variant",
        choices=tuple(sorted(BASELINE_VARIANTS)),
        default="B3",
        help=(
            "B0 random, B1 FashionCLIP-only, B2 retrieval+single-LLM, "
            "B3 current bounded multi-Agent"
        ),
    )
    parser.add_argument("--baseline-seed", type=int, default=20260917)
    parser.add_argument(
        "--polyvore-image-root",
        type=Path,
        default=Path(r"E:\01-style-dataset\p-outfit\images"),
    )
    parser.add_argument(
        "--fashionclip-cache",
        type=Path,
        default=WORKSPACE_ROOT
        / "artifacts"
        / "evaluation"
        / "v3"
        / "system_quality_fashionclip.sqlite3",
    )
    parser.add_argument(
        "--split",
        "--suite",
        action="append",
        dest="splits",
        choices=("validation", "holdout"),
        default=[],
        help="Run only the validation or holdout split; may be repeated",
    )
    parser.add_argument(
        "--group",
        action="append",
        dest="groups",
        choices=("core", "robustness", "rag", "api_e2e"),
        default=[],
        help="Run only selected evaluation groups; may be repeated",
    )
    parser.add_argument(
        "--track",
        action="append",
        dest="tracks",
        choices=("primary", "analysis"),
        default=[],
        help="Run only selected quality tracks; B0/B1 default to primary",
    )
    parser.add_argument(
        "--mode",
        choices=("deterministic", "configured"),
        default="deterministic",
        help="configured explicitly enables the project DeepSeek client",
    )
    parser.add_argument(
        "--database-dsn",
        default="",
        help="Base PostgreSQL DSN; defaults to STYLEFORGE_TEST_DATABASE_DSN",
    )
    parser.add_argument(
        "--print-full-report",
        action="store_true",
        help="Print every case result; the complete report is always written to --report",
    )
    parser.add_argument(
        "--context-policy",
        choices=("legacy", "current"),
        default="current",
        help="Eval-only preference context policy for same-model A/B runs",
    )
    parser.add_argument(
        "--vision-attributes",
        type=Path,
        help=(
            "Optional versioned P-Outfit visual-attribute cache. Omit it for the "
            "frozen metadata-only control run."
        ),
    )
    parser.add_argument(
        "--judge-cache",
        type=Path,
        help=(
            "Optional persistent cache for exact independent-judge requests. "
            "The path must stay inside the workspace."
        ),
    )
    parser.add_argument(
        "--judge-vision-attributes",
        type=Path,
        help=(
            "Optional frozen visual-attribute cache used only by the independent "
            "judge. Use the same path for every A/B arm."
        ),
    )
    parser.add_argument(
        "--judge-evidence-manifest",
        type=Path,
        help=(
            "Optional hash-bound product-evidence annotations used identically "
            "for every benchmark variant."
        ),
    )
    return parser


def main() -> int:
    configure_utf8_console()
    args = build_parser().parse_args()
    case_protocol = json.loads(args.cases.read_text(encoding="utf-8"))
    public_protocol = None
    if case_protocol.get("schema_version") == "styleforge.wardrobe-quality-benchmark.v4":
        from evals.public_wardrobe import DEFAULT_PATH as PUBLIC_PATH, load_public_manifest, source_hash, validate_visual_coverage
        from evals.runners.enrich_public_wardrobe import DEFAULT_CACHE, load_tasks
        from styleforge.pipelines.enrich_catalog_vision import _prompt_version
        from styleforge.vision.clothing_analysis import build_analysis_prompt

        args.vision_attributes = args.vision_attributes or DEFAULT_CACHE
        args.judge_vision_attributes = args.judge_vision_attributes or args.vision_attributes
        if not args.vision_attributes.is_file() or not args.judge_vision_attributes.is_file():
            raise SystemExit("Public wardrobe requires completed multimodal enrichment first")
        if source_hash(args.vision_attributes) != source_hash(args.judge_vision_attributes):
            raise SystemExit("Public generation and judge must use identical visual facts")
        public_manifest = load_public_manifest()
        load_tasks(public_manifest)
        validate_visual_coverage(public_manifest, load_visual_attribute_cache(args.vision_attributes),
                                 model=Settings.from_env().vision_model,
                                 prompt_version=_prompt_version(build_analysis_prompt()))
        public_protocol = {"schema_version": case_protocol["schema_version"],
                           "manifest_path": str(PUBLIC_PATH.resolve()), "manifest_sha256": source_hash(PUBLIC_PATH),
                           "cases_sha256": source_hash(args.cases),
                           "vision_cache_sha256": source_hash(args.vision_attributes),
                           "wardrobe_item_count": len(public_manifest["items"]),
                           "slot_counts": public_manifest["selection"]["selected_by_slot"],
                           "same_wardrobe_for_all_tasks": True, "independent_holdout": False}
    base_dsn = (
        args.database_dsn
        or os.getenv("STYLEFORGE_TEST_DATABASE_DSN", "").strip()
        or Settings.from_env().database_dsn
    )
    if not base_dsn:
        raise SystemExit("STYLEFORGE_TEST_DATABASE_DSN or --database-dsn is required")
    if args.variant == "B2" and args.mode != "configured":
        raise SystemExit(f"{args.variant} requires --mode configured")
    selected_tracks = set(args.tracks)
    if args.variant in {"B0", "B1"}:
        if selected_tracks and selected_tracks != {"primary"}:
            raise SystemExit("B0/B1 are defined only for --track primary")
        selected_tracks = {"primary"}
    fashionclip_cache = args.fashionclip_cache.resolve()
    if not fashionclip_cache.is_relative_to(WORKSPACE_ROOT):
        raise SystemExit("--fashionclip-cache must stay inside the workspace")
    vision_attributes_path = (
        args.vision_attributes.resolve() if args.vision_attributes is not None else None
    )
    if vision_attributes_path is not None:
        if not vision_attributes_path.is_relative_to(WORKSPACE_ROOT):
            raise SystemExit("--vision-attributes must stay inside the workspace")
        if not vision_attributes_path.is_file():
            raise SystemExit(f"--vision-attributes not found: {vision_attributes_path}")
    judge_cache_path = args.judge_cache.resolve() if args.judge_cache is not None else None
    if judge_cache_path is not None and not judge_cache_path.is_relative_to(WORKSPACE_ROOT):
        raise SystemExit("--judge-cache must stay inside the workspace")
    judge_cache = JudgeResultCache(judge_cache_path) if judge_cache_path is not None else None
    judge_evidence_path = (
        args.judge_evidence_manifest.resolve()
        if args.judge_evidence_manifest is not None
        else None
    )
    if judge_evidence_path is not None:
        if not judge_evidence_path.is_relative_to(WORKSPACE_ROOT):
            raise SystemExit("--judge-evidence-manifest must stay inside the workspace")
        if not judge_evidence_path.is_file():
            raise SystemExit(f"--judge-evidence-manifest not found: {judge_evidence_path}")
    judge_vision_attributes_path = (
        args.judge_vision_attributes.resolve()
        if args.judge_vision_attributes is not None
        else None
    )
    if judge_vision_attributes_path is not None:
        if not judge_vision_attributes_path.is_relative_to(WORKSPACE_ROOT):
            raise SystemExit("--judge-vision-attributes must stay inside the workspace")
        if not judge_vision_attributes_path.is_file():
            raise SystemExit(
                f"--judge-vision-attributes not found: {judge_vision_attributes_path}"
            )
    executor, cleanup = _workflow_executor(
        base_dsn,
        configured_llm=args.mode == "configured",
        system_variant=args.variant,
        baseline_seed=args.baseline_seed,
        polyvore_image_root=args.polyvore_image_root,
        fashionclip_cache=fashionclip_cache,
        vision_attributes_path=vision_attributes_path,
        judge_vision_attributes_path=judge_vision_attributes_path,
        judge_cache=judge_cache,
        context_policy=args.context_policy,
    )
    try:
        report = evaluate_benchmark(
            executor,
            cases_path=args.cases,
            selected_ids=set(args.case_ids),
            selected_suites=set(args.splits),
            selected_groups=set(args.groups),
            selected_tracks=selected_tracks,
            execution_mode=(args.mode if args.variant in {"B2", "B3"} else None),
            judge_evidence_manifest=judge_evidence_path,
            progress_callback=lambda index, total, result: print(
                f"[{index}/{total}] {result['id']} "
                f"{'PASS' if result['passed'] else 'FAIL'} "
                f"{result['duration_ms']:.0f}ms",
                flush=True,
            ),
        )
        report["mode"] = args.mode
        report["variant"] = args.variant
        report["selected_tracks"] = sorted(selected_tracks)
        report["context_policy"] = args.context_policy
        judge_settings = Settings.from_env()
        report["judge_protocol"] = {
            **report["judge_protocol"],
            "provider_model": judge_settings.deepseek_model if args.mode == "configured" else "",
            "generation_model": judge_settings.deepseek_model if args.mode == "configured" else "",
            "same_model_as_generation": args.mode == "configured",
            "human_calibration": {
                "available": False,
                "agreement_rate": None,
                "cohens_kappa": None,
            },
        }
        if public_protocol is not None:
            unchanged = (source_hash(PUBLIC_PATH) == public_protocol["manifest_sha256"]
                         and source_hash(args.cases) == public_protocol["cases_sha256"]
                         and source_hash(args.vision_attributes) == public_protocol["vision_cache_sha256"]
                         and source_hash(args.judge_vision_attributes) == public_protocol["vision_cache_sha256"])
            report["public_wardrobe_protocol"] = {**public_protocol, "unchanged_during_run": unchanged}
        report["vision_attributes"] = {
            "enabled": vision_attributes_path is not None,
            "path": str(vision_attributes_path) if vision_attributes_path else "",
            "sha256": (
                hashlib.sha256(vision_attributes_path.read_bytes()).hexdigest()
                if vision_attributes_path
                else ""
            ),
            "completed_item_count": (
                len(load_visual_attribute_cache(vision_attributes_path))
                if vision_attributes_path
                else 0
            ),
        }
        report["judge_cache"] = (
            judge_cache.metadata()
            if judge_cache is not None
            else {"enabled": False, "hits": 0, "misses": 0}
        )
        report["judge_vision_attributes"] = {
            "enabled": judge_vision_attributes_path is not None,
            "path": (
                str(judge_vision_attributes_path) if judge_vision_attributes_path else ""
            ),
            "sha256": (
                hashlib.sha256(judge_vision_attributes_path.read_bytes()).hexdigest()
                if judge_vision_attributes_path
                else ""
            ),
            "completed_item_count": (
                len(load_visual_attribute_cache(judge_vision_attributes_path))
                if judge_vision_attributes_path
                else 0
            ),
        }
        write_json_atomic(args.report, report)
        console_report = (
            report
            if args.print_full_report
            else {
                "mode": report["mode"],
                "variant": report["variant"],
                "context_policy": report["context_policy"],
                "case_count": report["case_count"],
                "passed_count": report["passed_count"],
                "metrics": report["metrics"],
                "metrics_by_route": report["metrics_by_route"],
                "metrics_by_fixture": report["metrics_by_fixture"],
                "metrics_by_split": report["metrics_by_split"],
                "metrics_by_evaluation_group": report["metrics_by_evaluation_group"],
                "metrics_by_suite": report["metrics_by_suite"],
                "issue_counts": report["issue_counts"],
                "failed_case_ids": [
                    result["id"] for result in report["results"] if not result["passed"]
                ],
                "report": str(args.report.resolve()),
            }
        )
        print(json.dumps(console_report, ensure_ascii=False, indent=2))
        valid_protocol = public_protocol is None or report["public_wardrobe_protocol"]["unchanged_during_run"]
        return 0 if report["passed_count"] == report["case_count"] and valid_protocol else 1
    finally:
        cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
