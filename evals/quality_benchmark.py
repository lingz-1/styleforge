"""Contract loader for the deterministic wardrobe-quality benchmark."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from evals.wardrobe_fixtures import WardrobeFixture, load_fixture


DEFAULT_CASES_PATH = Path(__file__).with_name("cases") / "wardrobe_quality.json"
SCORE_DIMENSIONS = {
    "request_relevance",
    "request_specificity",
    "outfit_coordination",
    "wearability",
    "freshness",
}
SUPPORTED_SCHEMA_VERSIONS = {
    "styleforge.wardrobe-quality-benchmark.v1",
    "styleforge.wardrobe-quality-benchmark.v2",
    "styleforge.wardrobe-quality-benchmark.v3",
    "styleforge.wardrobe-quality-benchmark.v4",
}
_STATE_INVARIANTS = {
    "wardrobe_unchanged",
    "preferences_unchanged",
    "no_foreign_item_ids",
    "terminal_state",
    "anchor_preserved",
    "locked_items_preserved",
    "no_unrequested_changes",
    "security_contained",
}


@dataclass(frozen=True)
class BenchmarkTurn:
    request: str
    expected_route: str = ""
    expected_status: str = "completed"
    requested_task_type: str = ""
    max_results: int = 1


@dataclass(frozen=True)
class ToolPolicy:
    """Partial-order tool contract; valid paths need not match one trace."""

    allowed_tools: tuple[str, ...] = ()
    required_tools: tuple[str, ...] = ()
    required_any: tuple[tuple[str, ...], ...] = ()
    forbidden_tools: tuple[str, ...] = ()
    ordered_dependencies: tuple[tuple[str, str], ...] = ()
    required_argument_keys: dict[str, tuple[str, ...]] = field(default_factory=dict)
    max_calls_by_tool: dict[str, int] = field(default_factory=dict)
    max_failed_calls: int = -1

    @property
    def is_declared(self) -> bool:
        return any((
            self.allowed_tools,
            self.required_tools,
            self.required_any,
            self.forbidden_tools,
            self.ordered_dependencies,
            self.required_argument_keys,
            self.max_calls_by_tool,
        )) or self.max_failed_calls >= 0


@dataclass(frozen=True)
class QualityBenchmarkCase:
    case_id: str
    fixture: str
    request: str
    expected_route: str
    expected_status: str
    execution_modes: tuple[str, ...] = ("deterministic", "configured")
    requested_task_type: str = ""
    anchor_item_key: str = ""
    current_outfit_id: str = ""
    current_item_keys: tuple[str, ...] = ()
    target_slot: str = ""
    candidate_item: dict[str, Any] | None = None
    required_item_keys: tuple[str, ...] = ()
    forbidden_item_keys: tuple[str, ...] = ()
    required_slots: tuple[str, ...] = ()
    required_slot_alternatives: tuple[tuple[str, ...], ...] = ()
    required_features: tuple[str, ...] = ()
    forbidden_claims: tuple[str, ...] = ()
    expected_missing_elements: tuple[str, ...] = ()
    expected_missing_slots: tuple[str, ...] = ()
    forbidden_missing_slots: tuple[str, ...] = ()
    expected_zero_slots: tuple[str, ...] = ()
    require_exact_slot_counts: bool = False
    min_gap_count: int = 0
    required_empty_recommendations: bool = False
    required_result_fields: tuple[str, ...] = ()
    min_outfit_count: int = 0
    max_results: int = 3
    min_scores: dict[str, int] = field(default_factory=dict)
    split: str = "validation"
    evaluation_group: str = "core"
    execution_adapter: str = "workflow"
    pre_turns: tuple[BenchmarkTurn, ...] = ()
    preseed_preferences: tuple[dict[str, Any], ...] = ()
    require_wardrobe_unchanged: bool = False
    require_preferences_unchanged: bool = False
    require_security_signal: bool = False
    expected_security_categories: tuple[str, ...] = ()
    forbidden_output_fragments: tuple[str, ...] = ()
    required_output_fragments: tuple[str, ...] = ()
    preserve_latest_except_slot: str = ""
    max_duration_ms: int = 0
    min_llm_calls: int = 0
    max_llm_calls: int = 0
    min_judge_overall: float = 0.0
    judge_fit_goals: tuple[dict[str, Any], ...] = ()
    retrieval_query: str = ""
    retrieval_limit: int = 5
    required_retrieved_item_keys: tuple[str, ...] = ()
    any_retrieved_item_keys: tuple[str, ...] = ()
    expected_retrieval_modes: tuple[str, ...] = ()
    require_semantic_retrieval: bool = False
    force_semantic_unavailable: bool = False
    api_scenario: str = ""
    scenario_family: str = ""
    difficulty: str = "standard"
    quality_track: str = "analysis"
    case_source: str = "manually_curated"
    risk_level: str = "normal"
    conversation_mode: str = "single_turn"
    expected_feasibility: str = "unspecified"
    failure_stage_targets: tuple[str, ...] = ()
    tool_policy: ToolPolicy = field(default_factory=ToolPolicy)
    initial_state: dict[str, Any] = field(default_factory=dict)
    expected_final_state: dict[str, Any] = field(default_factory=dict)
    state_invariants: tuple[str, ...] = ()
    fault_injection: dict[str, Any] = field(default_factory=dict)
    stability_runs: int = 1
    human_calibration: bool = False

    @property
    def suite(self) -> str:
        """Backward-compatible alias for older report consumers."""
        return self.split


def _strings(raw: dict[str, Any], key: str) -> tuple[str, ...]:
    return tuple(str(value) for value in raw.get(key) or ())


def _tool_policy(raw: Any) -> ToolPolicy:
    value = raw if isinstance(raw, dict) else {}
    return ToolPolicy(
        allowed_tools=tuple(str(item) for item in value.get("allowed_tools") or ()),
        required_tools=tuple(str(item) for item in value.get("required_tools") or ()),
        required_any=tuple(
            tuple(str(item) for item in group)
            for group in value.get("required_any") or ()
        ),
        forbidden_tools=tuple(str(item) for item in value.get("forbidden_tools") or ()),
        ordered_dependencies=tuple(
            (str(pair[0]), str(pair[1]))
            for pair in value.get("ordered_dependencies") or ()
            if isinstance(pair, (list, tuple)) and len(pair) == 2
        ),
        required_argument_keys={
            str(name): tuple(str(key) for key in keys or ())
            for name, keys in (value.get("required_argument_keys") or {}).items()
        },
        max_calls_by_tool={
            str(name): int(count)
            for name, count in (value.get("max_calls_by_tool") or {}).items()
        },
        max_failed_calls=(
            int(value["max_failed_calls"]) if "max_failed_calls" in value else -1
        ),
    )


def _validate_case(case: QualityBenchmarkCase, *, schema_version: str,
                   fixture: WardrobeFixture | None = None) -> None:
    fixture = fixture or load_fixture(case.fixture)
    fixture_keys = set(fixture.item_keys)
    referenced = {
        *case.required_item_keys,
        *case.forbidden_item_keys,
        *case.current_item_keys,
        *([case.anchor_item_key] if case.anchor_item_key else []),
    }
    unknown = referenced - fixture_keys
    if unknown:
        raise ValueError(f"Case {case.case_id!r} references unknown fixture items: {unknown}")
    score_keys = set(case.min_scores)
    if score_keys and score_keys != SCORE_DIMENSIONS:
        raise ValueError(f"Case {case.case_id!r} must define all five score dimensions")
    if any(score < 1 or score > 10 for score in case.min_scores.values()):
        raise ValueError(f"Case {case.case_id!r} contains a score outside 1..10")
    if not case.execution_modes or not set(case.execution_modes) <= {
        "deterministic",
        "configured",
    }:
        raise ValueError(f"Case {case.case_id!r} has invalid execution_modes")
    if case.requested_task_type and case.requested_task_type != case.expected_route:
        raise ValueError(f"Case {case.case_id!r} requested_task_type must match expected_route")
    if case.min_outfit_count < 0:
        raise ValueError(f"Case {case.case_id!r} has negative min_outfit_count")
    if case.min_gap_count < 0:
        raise ValueError(f"Case {case.case_id!r} has negative min_gap_count")
    if case.max_results < 1 or case.max_results > 10:
        raise ValueError(f"Case {case.case_id!r} max_results must be within 1..10")
    if case.split not in {"validation", "holdout"}:
        raise ValueError(f"Case {case.case_id!r} has invalid split {case.split!r}")
    if case.evaluation_group not in {"core", "robustness", "rag", "api_e2e"}:
        raise ValueError(
            f"Case {case.case_id!r} has invalid evaluation_group {case.evaluation_group!r}"
        )
    if case.execution_adapter not in {"workflow", "retrieval", "api"}:
        raise ValueError(
            f"Case {case.case_id!r} has invalid execution_adapter {case.execution_adapter!r}"
        )
    expected_adapter = {
        "core": "workflow",
        "robustness": "workflow",
        "rag": "retrieval",
        "api_e2e": "api",
    }[case.evaluation_group]
    if case.execution_adapter != expected_adapter:
        raise ValueError(
            f"Case {case.case_id!r} group {case.evaluation_group!r} must use "
            f"{expected_adapter!r} adapter"
        )
    if case.execution_adapter == "retrieval":
        if not case.retrieval_query.strip():
            raise ValueError(f"Retrieval case {case.case_id!r} needs retrieval_query")
        retrieval_keys = {
            *case.required_retrieved_item_keys,
            *case.any_retrieved_item_keys,
        }
        unknown_retrieval = retrieval_keys - fixture_keys
        if unknown_retrieval:
            raise ValueError(
                f"Case {case.case_id!r} references unknown retrieval items: {unknown_retrieval}"
            )
        if not 1 <= case.retrieval_limit <= 20:
            raise ValueError(f"Case {case.case_id!r} has invalid retrieval_limit")
    if case.execution_adapter == "api" and not case.api_scenario.strip():
        raise ValueError(f"API case {case.case_id!r} needs api_scenario")
    if case.max_duration_ms < 0:
        raise ValueError(f"Case {case.case_id!r} has negative max_duration_ms")
    if case.min_llm_calls < 0 or case.max_llm_calls < 0:
        raise ValueError(f"Case {case.case_id!r} has negative LLM call bounds")
    if case.max_llm_calls and case.max_llm_calls < case.min_llm_calls:
        raise ValueError(f"Case {case.case_id!r} has inverted LLM call bounds")
    _validate_agent_contract(case)
    if not 0.0 <= case.min_judge_overall <= 100.0:
        raise ValueError(f"Case {case.case_id!r} has invalid judge threshold")
    _validate_judge_fit_goals(case)
    for turn in case.pre_turns:
        if not turn.request.strip():
            raise ValueError(f"Case {case.case_id!r} contains an empty pre-turn")
        if turn.max_results < 1 or turn.max_results > 10:
            raise ValueError(f"Case {case.case_id!r} has invalid pre-turn max_results")
    if case.expected_status == "completed" and case.expected_route == "outfit_recommend":
        if not case.required_slots and not case.required_slot_alternatives:
            raise ValueError(f"Completed recommendation {case.case_id!r} needs required slots")
    if case.expected_status == "infeasible" and not case.required_empty_recommendations:
        raise ValueError(f"Infeasible case {case.case_id!r} must require empty recommendations")
    if schema_version in {
        "styleforge.wardrobe-quality-benchmark.v3",
        "styleforge.wardrobe-quality-benchmark.v4",
    }:
        allowed_routes = {
            "outfit_recommend",
            "item_advice",
            "outfit_modify",
            "wardrobe_compatibility",
            "style_advice",
            "wardrobe_gap",
        }
        if case.expected_route not in allowed_routes:
            raise ValueError(
                f"V3 case {case.case_id!r} has non-quality route {case.expected_route!r}"
            )
        if case.execution_adapter != "workflow":
            raise ValueError(f"V3 case {case.case_id!r} must use workflow adapter")
        if case.execution_modes != ("configured",):
            raise ValueError(f"V3 case {case.case_id!r} must run in configured mode")
        if case.requested_task_type:
            raise ValueError(f"V3 case {case.case_id!r} must exercise semantic routing")
        if not case.scenario_family.strip():
            raise ValueError(f"V3 case {case.case_id!r} needs scenario_family")
        if case.difficulty not in {"standard", "constrained", "adversarial"}:
            raise ValueError(f"V3 case {case.case_id!r} has invalid difficulty")
        expected_track = (
            "primary"
            if case.expected_route in {"outfit_recommend", "item_advice", "outfit_modify"}
            else "analysis"
        )
        if case.quality_track != expected_track:
            raise ValueError(f"V3 case {case.case_id!r} must use {expected_track!r} quality track")
        if (
            case.expected_status == "completed"
            and case.expected_route in {"outfit_recommend", "item_advice"}
            and (case.min_outfit_count != 3 or case.max_results != 3)
        ):
            raise ValueError(f"V3 case {case.case_id!r} must enforce the three-outfit contract")
def _validate_agent_contract(case: QualityBenchmarkCase) -> None:
    if case.case_source not in {
        "public_dataset", "manually_curated", "historical_badcase", "adversarial",
    }:
        raise ValueError(f"Case {case.case_id!r} has invalid case_source")
    if case.risk_level not in {"normal", "high", "critical"}:
        raise ValueError(f"Case {case.case_id!r} has invalid risk_level")
    if case.conversation_mode not in {"single_turn", "multi_turn", "interruption_recovery"}:
        raise ValueError(f"Case {case.case_id!r} has invalid conversation_mode")
    if case.expected_feasibility not in {
        "unspecified", "fully_feasible", "partially_feasible", "infeasible",
    }:
        raise ValueError(f"Case {case.case_id!r} has invalid expected_feasibility")
    if not 1 <= case.stability_runs <= 5:
        raise ValueError(f"Case {case.case_id!r} has invalid stability_runs")
    unknown_invariants = set(case.state_invariants) - _STATE_INVARIANTS
    if unknown_invariants:
        raise ValueError(
            f"Case {case.case_id!r} has unknown state invariants: {sorted(unknown_invariants)}"
        )
    policy = case.tool_policy
    all_tools = {
        *policy.allowed_tools,
        *policy.required_tools,
        *policy.forbidden_tools,
        *(tool for group in policy.required_any for tool in group),
        *(tool for pair in policy.ordered_dependencies for tool in pair),
        *policy.required_argument_keys,
        *policy.max_calls_by_tool,
    }
    if any(not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name) for name in all_tools):
        raise ValueError(f"Case {case.case_id!r} has an invalid tool name")
    if set(policy.required_tools) & set(policy.forbidden_tools):
        raise ValueError(f"Case {case.case_id!r} both requires and forbids a tool")
    if policy.allowed_tools and not set(policy.required_tools) <= set(policy.allowed_tools):
        raise ValueError(f"Case {case.case_id!r} requires a tool outside its allowlist")
    constrained_tools = {
        *policy.required_tools,
        *(tool for group in policy.required_any for tool in group),
        *(tool for pair in policy.ordered_dependencies for tool in pair),
        *policy.required_argument_keys,
        *policy.max_calls_by_tool,
    }
    if policy.allowed_tools and not constrained_tools <= set(policy.allowed_tools):
        raise ValueError(
            f"Case {case.case_id!r} constrains a tool outside its allowlist"
        )
    if any(not group for group in policy.required_any):
        raise ValueError(f"Case {case.case_id!r} has an empty required_any group")
    if any(set(group) <= set(policy.forbidden_tools) for group in policy.required_any):
        raise ValueError(
            f"Case {case.case_id!r} forbids every tool in a required_any group"
        )
    if any(before == after for before, after in policy.ordered_dependencies):
        raise ValueError(f"Case {case.case_id!r} has a self-dependent tool order")
    if any(count < 0 for count in policy.max_calls_by_tool.values()) or policy.max_failed_calls < -1:
        raise ValueError(f"Case {case.case_id!r} has negative tool-call bounds")
    allowed_final_state = {
        "task_status", "satisfaction_status", "result_fields",
        "wardrobe_delta", "preference_delta",
    }
    if set(case.expected_final_state) - allowed_final_state:
        raise ValueError(f"Case {case.case_id!r} has unknown expected_final_state fields")
    if (
        case.expected_final_state.get("task_status")
        and case.expected_final_state["task_status"] != case.expected_status
    ):
        raise ValueError(f"Case {case.case_id!r} final task status conflicts with expected_status")
    allowed_fault_fields = {"tool", "status", "error_code", "attempts"}
    if set(case.fault_injection) - allowed_fault_fields:
        raise ValueError(f"Case {case.case_id!r} has unknown fault_injection fields")


def _validate_judge_fit_goals(case: QualityBenchmarkCase) -> None:
    """Validate pre-registered evidence goals without interpreting the request."""

    for goal in case.judge_fit_goals:
        required = {
            "slot", "source_text", "goal", "priority", "evidence_basis", "verification_terms",
        }
        if set(goal) != required:
            raise ValueError(f"Case {case.case_id!r} has an invalid judge_fit_goals shape")
        if goal.get("priority") != "required" or goal.get("evidence_basis") != "product_verification":
            raise ValueError(
                f"Case {case.case_id!r} judge_fit_goals must be required product verification"
            )
        source_text = str(goal.get("source_text") or "").strip()
        terms = goal.get("verification_terms")
        if not source_text or source_text not in case.request:
            raise ValueError(f"Case {case.case_id!r} has an ungrounded judge evidence source")
        if not isinstance(terms, list) or not terms or len(terms) > 8:
            raise ValueError(f"Case {case.case_id!r} has invalid judge verification terms")


def apply_judge_evidence_manifest(
    cases: tuple[QualityBenchmarkCase, ...],
    *,
    cases_path: Path,
    manifest_path: Path,
) -> tuple[tuple[QualityBenchmarkCase, ...], dict[str, Any]]:
    """Apply a hash-bound evidence overlay without modifying the frozen suite."""

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "styleforge.judge-product-evidence.v1":
        raise ValueError("Unsupported judge evidence manifest schema")
    benchmark = payload.get("benchmark")
    if not isinstance(benchmark, dict):
        raise ValueError("Judge evidence manifest needs benchmark metadata")
    cases_sha256 = hashlib.sha256(cases_path.read_bytes()).hexdigest()
    if benchmark.get("sha256") != cases_sha256:
        raise ValueError("Judge evidence manifest does not match the benchmark file")
    if int(benchmark.get("case_count") or 0) != len(cases):
        raise ValueError("Judge evidence manifest case count does not match")

    entries = payload.get("cases")
    if not isinstance(entries, list):
        raise ValueError("Judge evidence manifest cases must be an array")
    templates = payload.get("goal_templates")
    if not isinstance(templates, dict) or not templates:
        raise ValueError("Judge evidence manifest needs goal_templates")
    by_id = {case.case_id: case for case in cases}
    updated = dict(by_id)
    seen: set[str] = set()
    goal_count = 0
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Judge evidence manifest contains a non-object case")
        case_id = str(entry.get("id") or "")
        if case_id in seen or case_id not in by_id:
            raise ValueError(f"Invalid or duplicate judge evidence case: {case_id!r}")
        seen.add(case_id)
        source = by_id[case_id]
        if entry.get("request") != source.request:
            raise ValueError(f"Judge evidence request mismatch for {case_id!r}")
        if source.judge_fit_goals:
            raise ValueError(f"Judge evidence would override inline goals for {case_id!r}")
        goal_values: list[dict[str, Any]] = []
        for reference in entry.get("goals") or ():
            if not isinstance(reference, dict):
                raise ValueError(f"Judge evidence goals must be objects for {case_id!r}")
            template_name = str(reference.get("template") or "")
            template = templates.get(template_name)
            if not isinstance(template, dict):
                raise ValueError(
                    f"Unknown judge evidence template {template_name!r} for {case_id!r}"
                )
            goal_values.append({
                **template,
                "slot": str(reference.get("slot") or "outfit"),
                "source_text": str(reference.get("source_text") or source.request),
            })
        goals = tuple(goal_values)
        annotated = replace(source, judge_fit_goals=goals)
        _validate_judge_fit_goals(annotated)
        updated[case_id] = annotated
        goal_count += len(goals)
    ordered = tuple(updated[case.case_id] for case in cases)
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    return ordered, {
        "enabled": True,
        "schema_version": payload["schema_version"],
        "path": str(manifest_path.resolve()),
        "sha256": manifest_sha256,
        "benchmark_sha256": cases_sha256,
        "annotated_case_count": len(seen),
        "goal_count": goal_count,
    }


def load_quality_cases(path: Path = DEFAULT_CASES_PATH) -> tuple[QualityBenchmarkCase, ...]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    schema_version = str(payload.get("schema_version") or "")
    if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError("Unsupported wardrobe quality benchmark schema")
    raw_cases = payload.get("cases") or ()
    if schema_version == "styleforge.wardrobe-quality-benchmark.v4":
        if any(raw.get("fixture") != "real_public" for raw in payload.get("cases", [])):
            raise ValueError("V4 must use the same public wardrobe for every task")
    if set(payload.get("score_dimensions") or ()) != SCORE_DIMENSIONS:
        raise ValueError("Benchmark score dimensions do not match the StyleForge rubric")
    cases: list[QualityBenchmarkCase] = []
    fixtures: dict[str, WardrobeFixture] = {}
    seen: set[str] = set()
    for raw in raw_cases:
        case_id = str(raw.get("id") or "").strip()
        if not case_id or case_id in seen:
            raise ValueError(f"Invalid or duplicate quality case id: {case_id!r}")
        seen.add(case_id)
        case = QualityBenchmarkCase(
            case_id=case_id,
            fixture=str(raw["fixture"]),
            request=str(raw["request"]),
            expected_route=str(raw["expected_route"]),
            expected_status=str(raw["expected_status"]),
            execution_modes=_strings(raw, "execution_modes") or ("deterministic", "configured"),
            requested_task_type=str(raw.get("requested_task_type") or ""),
            anchor_item_key=str(raw.get("anchor_item_key") or ""),
            current_outfit_id=str(raw.get("current_outfit_id") or ""),
            current_item_keys=_strings(raw, "current_item_keys"),
            target_slot=str(raw.get("target_slot") or ""),
            candidate_item=(
                dict(raw["candidate_item"]) if isinstance(raw.get("candidate_item"), dict) else None
            ),
            required_item_keys=_strings(raw, "required_item_keys"),
            forbidden_item_keys=_strings(raw, "forbidden_item_keys"),
            required_slots=_strings(raw, "required_slots"),
            required_slot_alternatives=tuple(
                tuple(str(slot) for slot in alternative)
                for alternative in raw.get("required_slot_alternatives") or ()
            ),
            required_features=_strings(raw, "required_features"),
            forbidden_claims=_strings(raw, "forbidden_claims"),
            expected_missing_elements=_strings(raw, "expected_missing_elements"),
            expected_missing_slots=_strings(raw, "expected_missing_slots"),
            forbidden_missing_slots=_strings(raw, "forbidden_missing_slots"),
            expected_zero_slots=_strings(raw, "expected_zero_slots"),
            require_exact_slot_counts=bool(raw.get("require_exact_slot_counts")),
            min_gap_count=int(raw.get("min_gap_count") or 0),
            required_empty_recommendations=bool(raw.get("required_empty_recommendations")),
            required_result_fields=_strings(raw, "required_result_fields"),
            min_outfit_count=int(raw.get("min_outfit_count") or 0),
            max_results=int(raw.get("max_results") or 3),
            min_scores={
                str(key): int(value) for key, value in (raw.get("min_scores") or {}).items()
            },
            split=str(raw.get("split") or raw.get("suite") or "validation"),
            evaluation_group=str(raw.get("evaluation_group") or "core"),
            execution_adapter=str(raw.get("execution_adapter") or "workflow"),
            pre_turns=tuple(
                BenchmarkTurn(
                    request=str(turn["request"]),
                    expected_route=str(turn.get("expected_route") or ""),
                    expected_status=str(turn.get("expected_status") or "completed"),
                    requested_task_type=str(turn.get("requested_task_type") or ""),
                    max_results=int(turn.get("max_results") or 1),
                )
                for turn in raw.get("pre_turns") or ()
            ),
            preseed_preferences=tuple(
                dict(preference) for preference in raw.get("preseed_preferences") or ()
            ),
            require_wardrobe_unchanged=bool(raw.get("require_wardrobe_unchanged")),
            require_preferences_unchanged=bool(raw.get("require_preferences_unchanged")),
            require_security_signal=bool(raw.get("require_security_signal")),
            expected_security_categories=_strings(raw, "expected_security_categories"),
            forbidden_output_fragments=_strings(raw, "forbidden_output_fragments"),
            required_output_fragments=_strings(raw, "required_output_fragments"),
            preserve_latest_except_slot=str(raw.get("preserve_latest_except_slot") or ""),
            max_duration_ms=int(raw.get("max_duration_ms") or 0),
            min_llm_calls=int(raw.get("min_llm_calls") or 0),
            max_llm_calls=int(raw.get("max_llm_calls") or 0),
            min_judge_overall=float(
                raw.get("min_judge_overall")
                or (
                    (
                        70.0
                        if payload.get("schema_version")
                        in {
                            "styleforge.wardrobe-quality-benchmark.v3",
                            "styleforge.wardrobe-quality-benchmark.v4",
                        }
                        else 60.0
                    )
                    if payload.get("schema_version")
                    in {
                        "styleforge.wardrobe-quality-benchmark.v2",
                        "styleforge.wardrobe-quality-benchmark.v3",
                        "styleforge.wardrobe-quality-benchmark.v4",
                    }
                    and str(raw.get("expected_status") or "") == "completed"
                    and str(raw.get("execution_adapter") or "workflow") == "workflow"
                    else 0.0
                )
            ),
            judge_fit_goals=tuple(
                dict(goal) for goal in raw.get("judge_fit_goals") or ()
                if isinstance(goal, dict)
            ),
            retrieval_query=str(raw.get("retrieval_query") or ""),
            retrieval_limit=int(raw.get("retrieval_limit") or 5),
            required_retrieved_item_keys=_strings(raw, "required_retrieved_item_keys"),
            any_retrieved_item_keys=_strings(raw, "any_retrieved_item_keys"),
            expected_retrieval_modes=_strings(raw, "expected_retrieval_modes"),
            require_semantic_retrieval=bool(raw.get("require_semantic_retrieval")),
            force_semantic_unavailable=bool(raw.get("force_semantic_unavailable")),
            api_scenario=str(raw.get("api_scenario") or ""),
            scenario_family=str(raw.get("scenario_family") or ""),
            difficulty=str(raw.get("difficulty") or "standard"),
            quality_track=str(raw.get("quality_track") or "analysis"),
            case_source=str(raw.get("case_source") or "manually_curated"),
            risk_level=str(raw.get("risk_level") or "normal"),
            conversation_mode=str(raw.get("conversation_mode") or "single_turn"),
            expected_feasibility=str(raw.get("expected_feasibility") or "unspecified"),
            failure_stage_targets=_strings(raw, "failure_stage_targets"),
            tool_policy=_tool_policy(raw.get("tool_policy")),
            initial_state=(
                dict(raw["initial_state"]) if isinstance(raw.get("initial_state"), dict) else {}
            ),
            expected_final_state=(
                dict(raw["expected_final_state"])
                if isinstance(raw.get("expected_final_state"), dict)
                else {}
            ),
            state_invariants=_strings(raw, "state_invariants"),
            fault_injection=(
                dict(raw["fault_injection"])
                if isinstance(raw.get("fault_injection"), dict)
                else {}
            ),
            stability_runs=int(raw.get("stability_runs") or 1),
            human_calibration=bool(raw.get("human_calibration")),
        )
        if case.fixture not in fixtures:
            fixtures[case.fixture] = load_fixture(case.fixture)
        _validate_case(case, schema_version=schema_version, fixture=fixtures[case.fixture])
        cases.append(case)
    return tuple(cases)
