"""Evaluate context adherence against the frozen pre-fix behavior.

This benchmark is intentionally deterministic. It measures whether the context
pipeline selects the correct memory and thread-preference facts before an LLM
sees them. It does not claim to measure final answer quality.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
APPS_API_ROOT = WORKSPACE_ROOT / "apps" / "api"
if str(APPS_API_ROOT) not in sys.path:
    sys.path.insert(0, str(APPS_API_ROOT))

from styleforge.agentic.context.memory_context import PreferenceRetriever  # noqa: E402
from styleforge.agentic.context.thread_preferences import (  # noqa: E402
    parse_thread_preferences,
    update_thread_preferences,
)
from styleforge.common.console import configure_utf8_console  # noqa: E402
from styleforge.common.files import write_json_atomic  # noqa: E402
from styleforge.orchestration.semantic_router import LlmTaskRouter  # noqa: E402
from styleforge.services.memory_decay import effective_confidence, is_expired  # noqa: E402


DEFAULT_CASES = Path(__file__).resolve().parents[1] / "cases" / "context_adherence.json"
DEFAULT_REPORT = WORKSPACE_ROOT / "artifacts" / "evaluation" / "context_adherence_ab.json"
_NOW = datetime(2026, 8, 19, tzinfo=timezone.utc)
_BUCKETS = (
    "short_term_preferences",
    "contextual_preferences",
    "stable_preferences",
    "avoidances",
)
_LAYER_CAPS = {
    "short_term_preferences": 3,
    "contextual_preferences": 3,
    "stable_preferences": 4,
    "avoidances": 2,
}
_LEGACY_AGENT_BUCKETS = {
    "research": ("stable_preferences", "contextual_preferences"),
    "stylist": _BUCKETS,
    "critic": ("stable_preferences", "avoidances"),
}


def load_cases(path: Path = DEFAULT_CASES) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "styleforge.context-adherence.v1":
        raise ValueError("unsupported context-adherence case schema")
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("context-adherence cases must be a non-empty list")
    seen: set[str] = set()
    supported = {"retrieve", "thread_update", "route_separation"}
    for index, case in enumerate(cases, 1):
        case_id = str(case.get("id") or "")
        if not case_id or case_id in seen:
            raise ValueError(f"case {index} has an empty or duplicate id")
        if case.get("operation") not in supported:
            raise ValueError(f"case {case_id} has an unsupported operation")
        if not isinstance(case.get("expected_tokens"), list):
            raise ValueError(f"case {case_id} has no expected_tokens list")
        seen.add(case_id)
    return cases


def _preference(raw: dict[str, Any]) -> dict[str, Any]:
    value = str(raw.get("value") or raw.get("content") or "")
    return {
        "preference_id": str(raw.get("preference_id") or raw.get("id") or value),
        "active": True,
        "confidence": 0.9,
        "polarity": "positive",
        "lifecycle": "short_term",
        "dimension": str(raw.get("dimension") or raw.get("attribute") or "style"),
        "attribute": str(raw.get("attribute") or raw.get("dimension") or "style"),
        "value": value,
        "scope": {"type": "global"},
        "decay_policy": "none",
        "last_observed_at": "2026-08-10T00:00:00+00:00",
        **raw,
    }


def _signature_text(request: str) -> str:
    return request.casefold()


def _legacy_context_matches(scope: dict[str, Any], request: str) -> bool:
    signature = _signature_text(request)
    occasions = [str(value).casefold() for value in scope.get("occasions") or ()]
    if occasions:
        return any(value in signature for value in occasions)
    formality = str(scope.get("formality") or "").casefold()
    if formality:
        return formality in signature
    return True


def _legacy_resolve(
    preferences: list[dict[str, Any]], request: str, agent: str,
) -> dict[str, list[dict[str, Any]]]:
    allowed = _LEGACY_AGENT_BUCKETS[agent]
    scored: list[tuple[float, dict[str, Any]]] = []
    for preference in preferences:
        if not preference.get("active", True) or is_expired(preference, _NOW):
            continue
        confidence = effective_confidence(preference, _NOW)
        scored.append((confidence, {**preference, "confidence": round(confidence, 4)}))
    scored.sort(key=lambda row: row[0], reverse=True)
    buckets: dict[str, list[dict[str, Any]]] = {key: [] for key in _BUCKETS}
    avoidance_bar = 0.5 if agent == "critic" else 0.3
    for confidence, item in scored:
        scope = item.get("scope") or {}
        lifecycle = item.get("lifecycle") or "short_term"
        if (item.get("polarity") or "positive") == "negative":
            if confidence >= avoidance_bar:
                buckets["avoidances"].append(item)
            continue
        if scope.get("type") == "contextual":
            if not _legacy_context_matches(scope, request):
                continue
            buckets["contextual_preferences"].append(item)
            if lifecycle in {"long_term_candidate", "long_term"} and confidence >= 0.6:
                buckets["stable_preferences"].append(item)
            continue
        if lifecycle in {"long_term_candidate", "long_term"}:
            if confidence >= 0.6:
                buckets["stable_preferences"].append(item)
        elif confidence >= 0.25:
            buckets["short_term_preferences"].append(item)
    return {key: buckets[key] if key in allowed else [] for key in _BUCKETS}


def _entry_terms(item: dict[str, Any]) -> list[str]:
    return [
        str(item.get(key) or "").casefold()
        for key in ("dimension", "attribute", "value", "content")
        if item.get(key)
    ]


def _legacy_score(item: dict[str, Any], request: str) -> float:
    terms = _entry_terms(item)
    relevance = 1.0 if any(term in request.casefold() for term in terms) else 0.75
    scope_weight = 1.1 if (item.get("scope") or {}).get("type") == "contextual" else 1.0
    return float(item.get("confidence") or 0.0) * relevance * scope_weight


def _legacy_retrieve(agent: str, state: dict[str, Any]) -> list[dict[str, Any]]:
    raw = [_preference(item) for item in state.get("raw_preferences") or ()]
    pack = _legacy_resolve(raw, str(state.get("request") or ""), agent)
    output: list[dict[str, Any]] = []
    for layer in _BUCKETS:
        ranked = sorted(
            pack[layer],
            key=lambda item: _legacy_score(item, str(state.get("request") or "")),
            reverse=True,
        )
        for item in ranked[: _LAYER_CAPS[layer]]:
            output.append({**item, "layer": layer})
            if len(output) >= 8:
                return output
    return output


class LegacyPreferenceRetriever:
    """Eval-only adapter for the observed pre-fix preference read contract."""

    def retrieve(self, agent: str, state: dict[str, Any]) -> list[dict[str, Any]]:
        if agent not in _LEGACY_AGENT_BUCKETS:
            return []
        return _legacy_retrieve(agent, state)


def _legacy_thread_update(previous: dict[str, Any], request: str) -> dict[str, Any]:
    current = {
        key: list(previous.get(key) or [])
        for key in ("preferences", "constraints", "style_adjustments")
    }
    for bucket, entries in parse_thread_preferences(request).items():
        for entry in entries:
            key = (entry["attribute"], entry["value"])
            current[bucket] = [
                existing
                for existing in current[bucket]
                if (existing.get("attribute"), existing.get("value")) != key
            ]
            current[bucket].append(entry)
        current[bucket] = current[bucket][-6:]
    return current


def _default_look_briefs() -> list[dict[str, Any]]:
    return [
        {
            "brief_id": f"look-{index}",
            "title": title,
            "style_goal": goal,
            "color_direction": color,
            "silhouette_direction": silhouette,
            "retrieval_query": query,
            "avoid": [],
        }
        for index, (title, goal, color, silhouette, query) in enumerate(
            (
                ("协调", "协调通勤", "neutral", "balanced", "balanced office outfit"),
                ("利落", "利落通勤", "contrast", "structured", "structured office outfit"),
                ("轻松", "轻松通勤", "soft", "relaxed", "relaxed office outfit"),
            ),
            1,
        )
    ]


def _route_payload(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "task_type": case.get("task_type", "outfit_recommend"),
        "goal": case.get("goal", "通勤搭配"),
        "required_slots": [],
        "slot_choices": [],
        "preserve_slots": [],
        "item_constraints": [],
        "fit_goals": [],
        "retrieval_query": "office outfit",
        "scenarios": [],
        "look_briefs": _default_look_briefs() if case.get("with_look_briefs") else [],
    }


def _retrieve_tokens(items: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    tokens: list[str] = []
    ids: list[str] = []
    for item in items:
        preference_id = str(item.get("preference_id") or item.get("value") or "")
        ids.append(preference_id)
        tokens.append(f"{preference_id}@{item.get('layer')}")
    return tokens, ids


def _thread_tokens(view: dict[str, Any]) -> list[str]:
    tokens: list[str] = []
    for bucket in ("preferences", "constraints", "style_adjustments"):
        for item in view.get(bucket) or ():
            tokens.append(
                f"{bucket}:{item.get('attribute')}={item.get('value')}:{item.get('polarity')}"
            )
    return tokens


def _run_case(case: dict[str, Any], variant: str) -> tuple[list[str], list[str]]:
    operation = case["operation"]
    if operation == "retrieve":
        state = {
            "request": case.get("request", ""),
            "raw_preferences": [_preference(item) for item in case.get("raw_preferences") or ()],
            "thread_context": case.get("thread_context") or {},
        }
        items = (
            _legacy_retrieve(str(case.get("agent") or "stylist"), state)
            if variant == "legacy"
            else PreferenceRetriever(now=_NOW).retrieve(
                str(case.get("agent") or "stylist"), state,
            )
        )
        return _retrieve_tokens(items)
    if operation == "thread_update":
        previous = case.get("previous") or {}
        view = (
            _legacy_thread_update(previous, str(case.get("request") or ""))
            if variant == "legacy"
            else update_thread_preferences(
                previous,
                str(case.get("request") or ""),
                now="2026-08-19T00:00:00+00:00",
            )
        )
        return _thread_tokens(view), []
    payload = _route_payload(case)
    if variant == "legacy":
        present = bool(payload["look_briefs"]) and payload["task_type"] in {
            "outfit_recommend", "item_advice",
        }
        return [
            "style_plan_present" if present else "style_plan_absent",
            "warning_absent",
        ], []
    route = LlmTaskRouter._validated_route(payload, str(case.get("request") or "通勤搭配"))
    warnings = route.extracted.get("semantic_metadata_warnings") or []
    return [
        "style_plan_present" if "style_plan" in route.extracted else "style_plan_absent",
        "warning_present"
        if any(row.get("code") == "route_look_briefs_ignored" for row in warnings)
        else "warning_absent",
    ], []


def _variant_report(cases: list[dict[str, Any]], variant: str) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    category_counts: Counter[str] = Counter()
    category_passes: Counter[str] = Counter()
    true_positive = false_positive = false_negative = 0
    duplicate_count = retrieved_count = 0
    empty_expected_retrievals = leaked_retrievals = 0
    for case in cases:
        expected = list(case["expected_tokens"])
        error = ""
        try:
            actual, item_ids = _run_case(case, variant)
        except Exception as exc:  # pragma: no cover - reported as benchmark data
            actual, item_ids = [], []
            error = f"{type(exc).__name__}: {exc}"
        expected_counts = Counter(expected)
        actual_counts = Counter(actual)
        tp = sum((expected_counts & actual_counts).values())
        fp = sum((actual_counts - expected_counts).values())
        fn = sum((expected_counts - actual_counts).values())
        passed = not error and actual == expected
        category = str(case["category"])
        category_counts[category] += 1
        category_passes[category] += int(passed)
        true_positive += tp
        false_positive += fp
        false_negative += fn
        if case["operation"] == "retrieve":
            retrieved_count += len(item_ids)
            duplicate_count += len(item_ids) - len(set(item_ids))
            if not expected:
                empty_expected_retrievals += 1
                leaked_retrievals += int(bool(actual))
        results.append({
            "id": case["id"],
            "category": category,
            "passed": passed,
            "expected_tokens": expected,
            "actual_tokens": actual,
            "false_positive_count": fp,
            "false_negative_count": fn,
            "error": error,
        })
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 1.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    passed_count = sum(row["passed"] for row in results)
    return {
        "case_count": len(cases),
        "passed_count": passed_count,
        "metrics": {
            "exact_match_rate": round(passed_count / len(cases), 6),
            "micro_precision": round(precision, 6),
            "micro_recall": round(recall, 6),
            "micro_f1": round(f1, 6),
            "over_injection_rate": round(
                false_positive / (true_positive + false_positive), 6,
            ) if true_positive + false_positive else 0.0,
            "omission_rate": round(
                false_negative / (true_positive + false_negative), 6,
            ) if true_positive + false_negative else 0.0,
            "context_leakage_rate": round(
                leaked_retrievals / empty_expected_retrievals, 6,
            ) if empty_expected_retrievals else 0.0,
            "duplicate_memory_rate": round(
                duplicate_count / retrieved_count, 6,
            ) if retrieved_count else 0.0,
        },
        "metrics_by_category": {
            category: {
                "case_count": category_counts[category],
                "passed_count": category_passes[category],
                "exact_match_rate": round(
                    category_passes[category] / category_counts[category], 6,
                ),
            }
            for category in sorted(category_counts)
        },
        "results": results,
    }


def evaluate_context_adherence(cases_path: Path = DEFAULT_CASES) -> dict[str, Any]:
    cases = load_cases(cases_path)
    legacy = _variant_report(cases, "legacy")
    current = _variant_report(cases, "current")
    legacy_by_id = {row["id"]: row for row in legacy["results"]}
    current_by_id = {row["id"]: row for row in current["results"]}
    improvements = [
        case["id"] for case in cases
        if not legacy_by_id[case["id"]]["passed"] and current_by_id[case["id"]]["passed"]
    ]
    regressions = [
        case["id"] for case in cases
        if legacy_by_id[case["id"]]["passed"] and not current_by_id[case["id"]]["passed"]
    ]
    return {
        "schema_version": "styleforge.context-adherence-report.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cases_path": str(cases_path.resolve()),
        "benchmark_scope": "deterministic pre-LLM context selection",
        "case_count": len(cases),
        "variants": {"legacy": legacy, "current": current},
        "comparison": {
            "exact_match_delta": round(
                current["metrics"]["exact_match_rate"]
                - legacy["metrics"]["exact_match_rate"],
                6,
            ),
            "improved_case_count": len(improvements),
            "regressed_case_count": len(regressions),
            "improvements": improvements,
            "regressions": regressions,
        },
        "limitations": [
            "This is a targeted regression benchmark, so its pass-rate delta is not an estimate of production quality uplift.",
            "The legacy adapter freezes the observed pre-fix contracts; it is not a checkout of the entire historical application.",
            "Final natural-language answer quality still requires a same-model system benchmark.",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser


def main() -> None:
    configure_utf8_console()
    args = build_parser().parse_args()
    report = evaluate_context_adherence(args.cases)
    write_json_atomic(args.report, report)
    print(json.dumps({
        "case_count": report["case_count"],
        "legacy": report["variants"]["legacy"]["metrics"],
        "current": report["variants"]["current"]["metrics"],
        "comparison": report["comparison"],
        "report": str(args.report.resolve()),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
