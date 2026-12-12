from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

import evals.runners.evaluate_wardrobe_quality as quality_runner
from evals.quality_benchmark import (
    ToolPolicy,
    apply_judge_evidence_manifest,
    load_quality_cases,
)
from evals.runners.evaluate_wardrobe_quality import (
    _baseline_generation_fixture,
    JudgeResultCache,
    _cached_judge_system_result,
    _judge_fact_catalog,
    _project_fixed_judge_facts,
    _item_fact_text,
    _objective_evidence_for_outfit,
    _sum_judge_usage,
    _wilson_interval,
    evaluate_benchmark,
    evaluate_case,
)
from evals.wardrobe_fixtures import fixture_item_id, load_fixture
from styleforge.core.categories import infer_slot
from tests.helpers import make_item


SYSTEM_CASES = Path(__file__).resolve().parent.parent / "evals/cases/system_quality_v2.json"
SYSTEM_CASES_V3 = Path(__file__).resolve().parent.parent / "evals/cases/system_quality_v3.json"
PUBLIC_CASES_V4 = (
    Path(__file__).resolve().parent.parent / "evals/cases/system_quality_public_v4.json"
)
PRODUCT_EVIDENCE_V1 = (
    Path(__file__).resolve().parent.parent
    / "evals/cases/system_quality_product_evidence_v1.json"
)
ABLATION_CONFIG_V3 = (
    Path(__file__).resolve().parent.parent / "evals/config/system_quality_v3_ablations.json"
)


DIMENSIONS = {
    "request_relevance": 9,
    "request_specificity": 9,
    "outfit_coordination": 9,
    "wearability": 9,
    "freshness": 9,
}


def test_wilson_interval_exposes_small_sample_uncertainty() -> None:
    assert _wilson_interval(90, 100) == [0.825634, 0.944771]
    assert _wilson_interval(0, 0) == [0.0, 0.0]


def test_baseline_generation_uses_runtime_visual_facts_without_changing_membership() -> None:
    fixture = load_fixture("real_one_piece")
    first = fixture.items[0]
    enriched = replace(first, color="green", features=["formal", "sleeveless"],
                       attributes={"fit": "fitted"}, color_source="visual_inference")
    runtime = [*fixture.items[1:], enriched]
    projected = _baseline_generation_fixture(fixture, runtime, "runtime-user")
    assert projected.user_id == "runtime-user"
    assert projected.item_ids == fixture.item_ids
    assert projected.items[0] is enriched
    assert projected.items[0].color == "green"
    assert projected.items[0].features == ["formal", "sleeveless"]
    assert fixture.items[0] is first


def test_baseline_generation_rejects_missing_or_extra_runtime_items() -> None:
    import pytest

    fixture = load_fixture("real_one_piece")
    for runtime in (list(fixture.items[1:]), [*fixture.items, fixture.items[0]]):
        with pytest.raises(ValueError, match="membership"):
            _baseline_generation_fixture(fixture, runtime, "runtime-user")


class _CacheTestDiagnostics:
    def to_dict(self) -> dict:
        return {
            "provider_attempts": 1,
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "latency_ms": 500,
        }


class _CacheTestLlm:
    base_url = "https://api.deepseek.com"
    model = "deepseek-chat"

    def __init__(self) -> None:
        self.calls = 0

    def chat_json(self, **_: object) -> tuple[dict, _CacheTestDiagnostics]:
        self.calls += 1
        return {"dimension_scores": DIMENSIONS, "reasoning": "stable"}, _CacheTestDiagnostics()


def test_judge_cache_reuses_exact_request_across_instances(tmp_path: Path) -> None:
    cache_path = tmp_path / "judge-cache.json"
    kwargs = {
        "task_type": "outfit_recommend",
        "request": "适合通勤的搭配",
        "result": {"recommendations": [{"item_ids": ["a", "b"]}]},
        "selected_item_texts": ["a | top", "b | footwear"],
        "wardrobe_item_texts": ["a | top", "b | footwear"],
    }
    first_llm = _CacheTestLlm()
    first_result, first_called = _cached_judge_system_result(
        first_llm,
        JudgeResultCache(cache_path),
        **kwargs,
    )
    second_llm = _CacheTestLlm()
    second_cache = JudgeResultCache(cache_path)
    second_result, second_called = _cached_judge_system_result(
        second_llm,
        second_cache,
        **kwargs,
    )

    assert first_called is True
    assert first_llm.calls == 1
    assert second_called is False
    assert second_llm.calls == 0
    assert second_result["overall"] == first_result["overall"]
    assert second_result["diagnostics"]["cache_hit"] is True
    assert second_cache.hits == 1


def test_judge_cache_does_not_reuse_different_grounded_facts(tmp_path: Path) -> None:
    cache = JudgeResultCache(tmp_path / "judge-cache.json")
    llm = _CacheTestLlm()
    common = {
        "task_type": "outfit_recommend",
        "request": "适合通勤的搭配",
        "result": {"recommendations": [{"item_ids": ["a"]}]},
        "wardrobe_item_texts": ["a | top"],
    }

    _cached_judge_system_result(
        llm,
        cache,
        selected_item_texts=["a | top | black"],
        **common,
    )
    _, called = _cached_judge_system_result(
        llm,
        cache,
        selected_item_texts=["a | top | blue"],
        **common,
    )

    assert called is True
    assert llm.calls == 2
    assert cache.misses == 2


def test_benchmark_objective_evidence_uses_frozen_case_goals_not_runtime_diagnostics() -> None:
    base = next(case for case in load_quality_cases() if case.case_id == "commute-client-001")
    source_text = "专业但不要太严肃"
    case = replace(
        base,
        request=f"明天见客户，{source_text}，鞋适合久站",
        judge_fit_goals=({
            "slot": "footwear",
            "source_text": source_text,
            "goal": "鞋履具有明确缓震证据",
            "priority": "required",
            "evidence_basis": "product_verification",
            "verification_terms": ["cushioned"],
        },),
    )
    shoe = make_item(
        "shoe-1",
        "shoes",
        "Walking shoe",
        description="Cushioned insole",
    )

    rows = _objective_evidence_for_outfit(case, [shoe], candidate_index=1)

    assert len(rows) == 1
    assert rows[0]["status"] == "supported"
    assert rows[0]["item_ids"] == ["shoe-1"]
    assert rows[0]["evidence"][0]["quote"] == "Cushioned insole"


def test_frozen_product_evidence_is_a_per_outfit_hard_contract() -> None:
    fixture = load_fixture("commute")
    shoe = next(item for item in fixture.items if item.name == "黑色皮质乐福鞋")
    source_text = "鞋适合久站"
    base = next(case for case in load_quality_cases() if case.case_id == "commute-client-001")
    case = replace(
        base,
        request=f"明天见客户，{source_text}",
        required_slots=(),
        required_features=(),
        min_scores={},
        min_outfit_count=1,
        judge_fit_goals=({
            "slot": "footwear",
            "source_text": source_text,
            "goal": "鞋履具有明确缓震证据",
            "priority": "required",
            "evidence_basis": "product_verification",
            "verification_terms": ["cushioned"],
        },),
    )
    payload = {
        "task_type": "outfit_recommend",
        "status": "completed",
        "result": {"recommendations": [{"item_ids": [shoe.item_id]}]},
        "_independent_judge": {"overall": 80.0},
        "_outfit_judges": [{"rank": 1, "overall": 80.0}],
    }

    unknown = evaluate_case(case, payload, fixture)
    enriched = replace(shoe, features=(*shoe.features, "cushioned"))
    supported_fixture = replace(
        fixture,
        items=tuple(enriched if item.item_id == shoe.item_id else item for item in fixture.items),
    )
    supported = evaluate_case(case, payload, supported_fixture)

    assert unknown["outfit_quality"]["hard_valid_at_3"] == [False]
    assert unknown["outfit_quality"]["objective_evidence_at_3"][0][0]["status"] == "unknown"
    assert supported["outfit_quality"]["hard_valid_at_3"] == [True]
    assert supported["outfit_quality"]["objective_evidence_at_3"][0][0]["status"] == "supported"


def test_quality_case_loader_preserves_and_validates_frozen_judge_goals(tmp_path: Path) -> None:
    source = Path("evals/cases/wardrobe_quality.json")
    payload = json.loads(source.read_text(encoding="utf-8"))
    target = payload["cases"][0]
    source_text = "专业但不要太严肃"
    target["judge_fit_goals"] = [{
        "slot": "footwear",
        "source_text": source_text,
        "goal": "鞋履具有明确缓震证据",
        "priority": "required",
        "evidence_basis": "product_verification",
        "verification_terms": ["cushioned"],
    }]
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    loaded = load_quality_cases(cases_path)

    assert loaded[0].judge_fit_goals[0]["source_text"] == source_text

    target["judge_fit_goals"][0]["source_text"] = "用户没有说过的要求"
    cases_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="ungrounded judge evidence source"):
        load_quality_cases(cases_path)


def test_product_evidence_manifest_is_hash_bound_and_covers_all_primary_task_shapes(
    tmp_path: Path,
) -> None:
    cases = load_quality_cases(PUBLIC_CASES_V4)
    annotated, metadata = apply_judge_evidence_manifest(
        cases,
        cases_path=PUBLIC_CASES_V4,
        manifest_path=PRODUCT_EVIDENCE_V1,
    )
    covered = [case for case in annotated if case.judge_fit_goals]

    assert metadata["annotated_case_count"] == len(covered) == 32
    assert metadata["goal_count"] > metadata["annotated_case_count"]
    assert {case.expected_route for case in covered} == {
        "outfit_recommend",
        "item_advice",
        "outfit_modify",
    }
    assert all(
        goal["source_text"] == case.request
        for case in covered
        for goal in case.judge_fit_goals
    )

    bad_manifest = json.loads(PRODUCT_EVIDENCE_V1.read_text(encoding="utf-8"))
    bad_manifest["benchmark"]["sha256"] = "0" * 64
    bad_path = tmp_path / "bad-evidence.json"
    bad_path.write_text(json.dumps(bad_manifest, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match the benchmark"):
        apply_judge_evidence_manifest(
            cases,
            cases_path=PUBLIC_CASES_V4,
            manifest_path=bad_path,
        )


def test_sum_judge_usage_derives_total_tokens_from_provider_diagnostics() -> None:
    usage = _sum_judge_usage(
        [
            {
                "provider_attempts": 1,
                "retries": 0,
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "latency_ms": 500,
            },
            {
                "provider_attempts": 1,
                "retries": 1,
                "prompt_tokens": 80,
                "completion_tokens": 10,
                "latency_ms": 400,
            },
        ]
    )

    assert usage["logical_calls"] == 2
    assert usage["provider_attempts"] == 2
    assert usage["provider_retries"] == 1
    assert usage["total_tokens"] == 210


def test_item_fact_text_does_not_promote_loafers_to_functional_evidence() -> None:
    fixture = load_fixture("real_formal_separates")
    loafers = next(item for item in fixture.items if "Loafers" in item.name)

    fact = _item_fact_text(loafers)

    assert "Loafers" in fact
    assert "catalog_features=" in fact
    assert "comfortable" not in fact
    assert "formal" not in fact


def test_judge_fact_catalog_prefers_runtime_enrichment_over_frozen_fixture() -> None:
    fixture = load_fixture("real_formal_separates")
    original = fixture.items[0]
    enriched = replace(
        original,
        color="purple",
        color_source="visual_inference",
        features=tuple(dict.fromkeys((*original.features, "embroidered"))),
    )

    item_by_id, facts = _judge_fact_catalog(
        fixture.items,
        [enriched, *fixture.items[1:]],
    )

    assert item_by_id[original.item_id].color == "purple"
    selected_fact = next(fact for fact in facts if fact.startswith(original.item_id))
    assert "purple" in selected_fact
    assert "embroidered" in selected_fact


def test_fixed_judge_facts_project_same_visual_evidence_for_ab_arms() -> None:
    fixture = load_fixture("real_formal_separates")
    target = next(item for item in fixture.items if item.color == "unknown")
    cache = {
        str(target.dataset_item_id): {
            "status": "completed",
            "model": "vision-test",
            "prompt_version": "v1",
            "attributes": {
                "primary_color": "navy",
                "pattern": "striped",
                "style": ["formal"],
                "confidence": 0.95,
            },
        }
    }

    first = _project_fixed_judge_facts(fixture.items, cache)
    second = _project_fixed_judge_facts(fixture.items, cache)

    first_target = next(item for item in first if item.item_id == target.item_id)
    second_target = next(item for item in second if item.item_id == target.item_id)
    assert _item_fact_text(first_target) == _item_fact_text(second_target)
    assert first_target.color == "navy"
    assert "striped" in first_target.features
    assert "formal" not in first_target.features


def _wedding_payload(*, complete: bool = True) -> dict:
    keys = ["lace_dress", "nude_pumps", "black_blazer"]
    if complete:
        keys.append("pearl_earrings")
    return {
        "task_type": "item_advice",
        "status": "completed",
        "result": {
            "anchor_item": {"item_id": fixture_item_id("lace_dress")},
            "compatible_items_by_slot": {"footwear": [fixture_item_id("nude_pumps")]},
            "sample_outfits": [
                {
                    "item_ids": [fixture_item_id(key) for key in keys],
                    "dimension_scores": DIMENSIONS,
                }
            ],
        },
    }


def test_evaluate_case_accepts_complete_one_piece_result() -> None:
    case = next(case for case in load_quality_cases() if case.case_id == "item-wedding-046")
    result = evaluate_case(case, _wedding_payload(), load_fixture(case.fixture))
    assert result["passed"] is True
    assert result["issues"] == []
    assert result["top_slots"] == ["accessory", "footwear", "one_piece", "outerwear"]


def test_evaluate_case_enforces_partial_order_tool_contract() -> None:
    source = next(case for case in load_quality_cases() if case.case_id == "item-wedding-046")
    case = replace(
        source,
        tool_policy=ToolPolicy(
            allowed_tools=("search_wardrobe", "build_outfit"),
            required_tools=("build_outfit",),
            ordered_dependencies=(("search_wardrobe", "build_outfit"),),
            required_argument_keys={"build_outfit": ("item_ids",)},
            max_calls_by_tool={"search_wardrobe": 1},
            max_failed_calls=0,
        ),
    )
    payload = _wedding_payload()
    payload["_generation_tool_usage"] = {
        "calls": 2,
        "successful_calls": 2,
        "failed_calls": 0,
        "by_tool": {"search_wardrobe": 1, "build_outfit": 1},
        "trace": [
            {
                "sequence": 1,
                "tool": "search_wardrobe",
                "argument_keys": ["query"],
                "status": "ok",
            },
            {
                "sequence": 2,
                "tool": "build_outfit",
                "argument_keys": ["item_ids"],
                "status": "ok",
            },
        ],
    }

    passed = evaluate_case(case, payload, load_fixture(case.fixture))
    assert passed["tool_policy_declared"] is True
    assert passed["tool_policy_pass"] is True

    payload["_generation_tool_usage"]["trace"].reverse()
    failed = evaluate_case(case, payload, load_fixture(case.fixture))
    assert failed["tool_policy_pass"] is False
    assert "tool_order_violation" in failed["issue_categories"]


def test_tool_argument_contract_fails_when_the_tool_was_not_called() -> None:
    source = next(case for case in load_quality_cases() if case.case_id == "item-wedding-046")
    case = replace(
        source,
        tool_policy=ToolPolicy(
            required_argument_keys={"build_outfit": ("item_ids",)},
        ),
    )

    result = evaluate_case(case, _wedding_payload(), load_fixture(case.fixture))

    assert result["tool_policy_pass"] is False
    assert "tool_argument_call_missing" in result["issue_categories"]


def test_evaluate_case_exposes_ext_002_missing_accessory() -> None:
    case = next(case for case in load_quality_cases() if case.case_id == "item-wedding-046")
    result = evaluate_case(
        case,
        _wedding_payload(complete=False),
        load_fixture(case.fixture),
    )
    assert result["passed"] is False
    assert "required_slot_missing" in result["issue_categories"]
    assert any("accessory" in issue["detail"] for issue in result["issues"])


def test_evaluate_case_rejects_foreign_and_forbidden_items() -> None:
    case = next(case for case in load_quality_cases() if case.case_id == "commute-minimal-002")
    payload = {
        "task_type": "outfit_recommend",
        "status": "completed",
        "result": {
            "recommendations": [
                {
                    "item_ids": [
                        fixture_item_id("white_shirt"),
                        fixture_item_id("black_trousers"),
                        fixture_item_id("black_stilettos"),
                        "00000000-0000-0000-0000-000000000001",
                    ],
                    "dimension_scores": DIMENSIONS,
                }
            ]
        },
    }
    result = evaluate_case(case, payload, load_fixture(case.fixture))
    assert {"foreign_item", "forbidden_item_present"} <= set(result["issue_categories"])


def test_evaluate_case_labels_no_llm_payload_as_deterministic() -> None:
    case = next(case for case in load_quality_cases() if case.case_id == "commute-client-001")
    payload = {
        "task_type": "outfit_recommend",
        "status": "completed",
        "llm_enabled": False,
        "result": {
            "recommendations": [
                {
                    "item_ids": [
                        fixture_item_id("white_shirt"),
                        fixture_item_id("black_trousers"),
                        fixture_item_id("black_loafers"),
                    ]
                }
            ]
        },
    }

    result = evaluate_case(case, payload, load_fixture(case.fixture))

    assert result["generation_mode"] == "deterministic"
    assert result["runtime_debug"]["candidate_count"] == 0


def test_evaluate_case_preserves_safe_extension_validation_diagnostics() -> None:
    case = next(
        case for case in load_quality_cases() if case.case_id == "style-business-casual-049"
    )
    payload = {
        "run_id": "run-debug",
        "task_type": "style_advice",
        "status": "needs_clarification",
        "result": {"title": "Business casual", "summary": "需要补充信息"},
        "agentic_outcome": {
            "status": "ended",
            "extension_validation_failures": ["principles field required"],
        },
    }

    result = evaluate_case(case, payload, load_fixture(case.fixture))

    assert result["run_id"] == "run-debug"
    assert result["runtime_debug"]["agentic_status"] == "ended"
    assert result["runtime_debug"]["extension_validation_failures"] == ["principles field required"]


def test_evaluate_benchmark_aggregates_failures() -> None:
    def executor(case, fixture):
        if case.case_id == "item-wedding-046":
            return _wedding_payload(complete=False)
        return {
            "task_type": case.expected_route,
            "status": "execution_error",
            "result": {},
        }

    report = evaluate_benchmark(
        executor,
        selected_ids={"item-wedding-046", "no-solution-daily-036"},
    )
    assert report["case_count"] == 2
    assert report["passed_count"] == 0
    assert report["contract_passed_count"] == 0
    assert report["metrics"]["route_accuracy"] == 1.0
    assert report["issue_counts"]["required_slot_missing"] == 1
    assert report["issue_counts"]["status_mismatch"] == 1
    assert report["schema_version"] == "styleforge.wardrobe-quality-eval.v3"
    assert report["metrics"]["duration_ms"]["p50"] == 0.0


def test_evaluate_benchmark_reports_repeat_stability_without_best_of_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = next(case for case in load_quality_cases() if case.case_id == "item-wedding-046")
    case = replace(source, stability_runs=3)
    monkeypatch.setattr(quality_runner, "load_quality_cases", lambda _path: (case,))
    calls = 0

    def executor(_case, _fixture):
        nonlocal calls
        calls += 1
        payload = _wedding_payload()
        if calls == 2:
            payload = _wedding_payload(complete=False)
        return payload

    report = evaluate_benchmark(executor)

    assert calls == 3
    assert report["passed_count"] == 1
    stability = report["metrics"]["stability"]
    assert stability["case_count"] == 1
    assert stability["run_count"] == 3
    assert stability["single_run_pass_rate"] == 0.666667
    assert stability["pass_all_k_rate"] == 0.0
    assert stability["route_consistency_rate"] == 1.0
    assert stability["status_consistency_rate"] == 1.0
    assert stability["judge_stddev_mean"] is None
    assert report["results"][0]["stability"]["pass_all_k"] is False
    assert report["results"][0]["stability"]["passed_count"] == 2


def test_exception_before_semantic_route_is_unresolved_not_expected_route():
    def executor(case, fixture):
        raise RuntimeError("semantic provider unavailable")
    report = evaluate_benchmark(executor, selected_ids={"item-wedding-046"})
    assert report["metrics"]["route_accuracy"] == 0
    assert report["metrics"]["route_observed_count"] == 0
    assert report["metrics"]["route_unresolved_count"] == 1


def test_benchmark_retains_failed_semantic_provider_usage():
    from styleforge.llm.client import LlmInvalidJson

    def executor(case, fixture):
        error = LlmInvalidJson("JSON parsing failed")
        error.llm_usage = {
            "logical_calls": 1, "provider_attempts": 3, "provider_retries": 2,
            "prompt_tokens": 33, "completion_tokens": 21, "total_tokens": 54,
            "by_agent": {"semantic_router": 1},
        }
        raise error

    report = evaluate_benchmark(executor, selected_ids={"item-wedding-046"})
    result = report["results"][0]
    assert result["execution_error"] == "LlmInvalidJson"
    assert result["actual_route"] == ""
    assert result["llm_call_count"] == 1
    assert report["metrics"]["generation_llm"]["provider_attempts_total"] == 3
    assert report["metrics"]["generation_llm"]["total_tokens"] == 54
    assert report["results"][0]["actual_route"] == ""


def test_evaluate_benchmark_aggregates_generation_efficiency() -> None:
    case_id = "commute-client-001"

    def executor(case, fixture):
        return {
            "task_type": case.expected_route,
            "status": case.expected_status,
            "result": {
                "recommendations": [
                    {
                        "item_ids": [
                            fixture_item_id("white_shirt"),
                            fixture_item_id("black_trousers"),
                            fixture_item_id("black_loafers"),
                        ]
                    }
                ]
            },
            "_duration_ms": 250,
            "_first_result_ms": 180,
            "_total_llm_call_count": 3,
            "_generation_llm_usage": {
                "logical_calls": 3,
                "provider_attempts": 4,
                "provider_retries": 1,
                "prompt_tokens": 120,
                "completion_tokens": 30,
                "total_tokens": 150,
            },
            "_generation_tool_usage": {
                "calls": 2,
                "successful_calls": 2,
                "failed_calls": 0,
                "by_tool": {"search_wardrobe": 2},
            },
            "_generation_protocol_usage": {
                "errors": 1,
                "retryable_errors": 1,
                "by_agent": {"stylist": 1},
                "by_code": {"AGENT_PROTOCOL_ERROR": 1},
            },
            "_independent_judge": {"overall": 68.0},
        }

    report = evaluate_benchmark(executor, selected_ids={case_id})

    assert report["metrics"]["duration_ms"]["p50"] == 250
    assert report["metrics"]["first_result_ms"]["p50"] == 180
    assert report["metrics"]["generation_llm"]["logical_calls_average"] == 3
    assert report["metrics"]["generation_llm"]["total_tokens"] == 150
    assert report["metrics"]["generation_tools"]["calls_total"] == 2
    assert report["metrics"]["agent_protocol"]["errors_total"] == 1
    assert report["metrics"]["agent_protocol"]["recovered_cases"] == 1
    assert report["metrics"]["agent_protocol"]["clean_completion_rate"] == 0
    assert report["metrics"]["independent_judge"]["quality_passed_count"] == 0
    assert report["metrics"]["independent_judge"]["quality_pass_rate"] == 0
    assert report["results"][0]["quality_pass"] is False


def test_evaluate_benchmark_filters_lightweight_mode_and_groups_metrics() -> None:
    seen: list[str] = []

    def executor(case, fixture):
        seen.append(case.case_id)
        return {
            "task_type": case.expected_route,
            "status": case.expected_status,
            "result": {"recommendations": []},
        }

    report = evaluate_benchmark(executor, execution_mode="deterministic")

    assert report["case_count"] == 42
    assert len(seen) == 42
    assert set(report["metrics_by_route"]) == {"outfit_recommend"}
    assert report["metrics_by_route"]["outfit_recommend"]["case_count"] == 42


def test_system_quality_v2_freezes_forty_two_layered_real_cases() -> None:
    cases = load_quality_cases(SYSTEM_CASES)

    assert len(cases) == 42
    assert sum(case.split == "validation" for case in cases) == 26
    assert sum(case.split == "holdout" for case in cases) == 16
    assert Counter(case.evaluation_group for case in cases) == {
        "core": 24,
        "robustness": 8,
        "rag": 6,
        "api_e2e": 4,
    }
    assert Counter(case.execution_adapter for case in cases) == {
        "workflow": 32,
        "retrieval": 6,
        "api": 4,
    }
    assert all(case.execution_modes == ("configured",) for case in cases)
    assert all(not case.requested_task_type for case in cases)
    assert {case.expected_route for case in cases} == {
        "outfit_recommend",
        "outfit_modify",
        "item_advice",
        "style_advice",
        "wardrobe_compatibility",
        "wardrobe_gap",
        "wardrobe_retrieval",
        "api_isolation",
    }


def test_system_quality_v3_freezes_formal_quality_distribution() -> None:
    cases = load_quality_cases(SYSTEM_CASES_V3)

    assert len(cases) == 120
    assert Counter(case.expected_route for case in cases) == {
        "outfit_recommend": 40,
        "item_advice": 25,
        "outfit_modify": 20,
        "wardrobe_compatibility": 15,
        "style_advice": 10,
        "wardrobe_gap": 10,
    }
    assert Counter(case.split for case in cases) == {
        "validation": 60,
        "holdout": 60,
    }
    assert Counter(case.quality_track for case in cases) == {
        "primary": 85,
        "analysis": 35,
    }
    assert all(case.execution_adapter == "workflow" for case in cases)
    assert all(case.execution_modes == ("configured",) for case in cases)
    assert all(not case.requested_task_type for case in cases)
    assert len({case.request.strip().casefold() for case in cases}) == 120
    assert len({case.scenario_family for case in cases}) == 120


def test_system_quality_v3_enforces_three_outfits_and_real_wardrobe_scales() -> None:
    cases = load_quality_cases(SYSTEM_CASES_V3)
    three_outfit_cases = [
        case
        for case in cases
        if case.expected_status == "completed"
        and case.expected_route in {"outfit_recommend", "item_advice"}
    ]

    assert three_outfit_cases
    assert all(case.min_outfit_count == 3 for case in three_outfit_cases)
    assert all(case.max_results == 3 for case in three_outfit_cases)
    assert all(
        case.min_judge_overall >= 70 for case in cases if case.expected_status == "completed"
    )
    fixture_sizes = {case.fixture: len(load_fixture(case.fixture).items) for case in cases}
    assert any(size <= 15 for size in fixture_sizes.values())
    assert any(30 <= size <= 60 for size in fixture_sizes.values())
    assert any(size >= 100 for size in fixture_sizes.values())


def test_system_quality_v3_ablation_manifest_is_bound_to_frozen_cases() -> None:
    config = json.loads(ABLATION_CONFIG_V3.read_text(encoding="utf-8"))
    digest = hashlib.sha256(SYSTEM_CASES_V3.read_bytes()).hexdigest()

    assert config["benchmark"]["sha256"] == digest
    assert config["benchmark"]["case_count"] == 120
    assert [variant["id"] for variant in config["variants"]] == [
        "B0",
        "B1",
        "B2",
        "B3",
    ]
    assert [
        variant["id"]
        for variant in config["variants"]
        if variant["implementation_status"] == "ready"
    ] == ["B0", "B1", "B2", "B3"]
    assert config["variants"][0]["applicability"]["quality_tracks"] == ["primary"]
    assert config["variants"][2]["applicability"]["quality_tracks"] == [
        "primary",
        "analysis",
    ]


def test_each_returned_outfit_must_pass_the_frozen_hard_contract() -> None:
    case = next(case for case in load_quality_cases(SYSTEM_CASES_V3) if case.case_id == "V3-R01")
    case = replace(case, required_slots=("top", "bottom", "footwear"), min_outfit_count=3)
    complete = [fixture_item_id(key) for key in (
        "polyvore_raw_101427198", "polyvore_raw_96844260", "polyvore_raw_193817407")]
    payload = {"task_type": "outfit_recommend", "status": "completed", "result": {
        "recommendations": [{"item_ids": complete}, {"item_ids": complete}, {"item_ids": complete[:-1]}]},
        "_outfit_judges": [{"rank": rank, "overall": 90.0} for rank in range(1, 4)]}
    result = evaluate_case(case, payload, load_fixture(case.fixture))
    assert result["contract_protocol"] == "per_outfit_v2"
    assert result["contract_pass"] is False
    assert "outfit_hard_contract_failed" in result["issue_categories"]
    assert result["outfit_quality"]["hard_valid_at_3"] == [True, True, False]
    assert result["outfit_quality"]["hard_invalid_returned_indices"] == [3]


def test_system_quality_v3_reports_ranked_three_outfit_metrics() -> None:
    case = next(case for case in load_quality_cases(SYSTEM_CASES_V3) if case.case_id == "V3-R01")
    outfits = [
        {
            "item_ids": [
                fixture_item_id("polyvore_raw_101427198"),
                fixture_item_id("polyvore_raw_96844260"),
                fixture_item_id("polyvore_raw_193817407"),
            ]
        },
        {
            "item_ids": [
                fixture_item_id("polyvore_raw_203215884"),
                fixture_item_id("polyvore_raw_138881753"),
                fixture_item_id("polyvore_raw_194059150"),
            ]
        },
        {
            "item_ids": [
                fixture_item_id("polyvore_raw_137612937"),
                fixture_item_id("polyvore_raw_208592546"),
                fixture_item_id("polyvore_raw_193817407"),
            ]
        },
    ]
    payload = {
        "task_type": "outfit_recommend",
        "status": "completed",
        "llm_enabled": True,
        "result": {"recommendations": outfits},
        "_independent_judge": {"overall": 80.0},
        "_outfit_judges": [
            {"rank": 1, "overall": 80.0},
            {"rank": 2, "overall": 60.0},
            {"rank": 3, "overall": 75.0},
        ],
        "_judge_call_count": 3,
        "_judge_llm_usage": {"total_tokens": 900},
    }

    result = evaluate_case(case, payload, load_fixture(case.fixture))

    assert result["outfit_quality"]["top1"] == 80.0
    assert result["outfit_quality"]["mean_at_3"] == 71.67
    assert result["outfit_quality"]["pass_at_3"] is True
    assert result["outfit_quality"]["diversity_at_3"] > 0
    assert result["outfit_quality"]["duplicate_at_3"] == 0
    assert result["judge_call_count"] == 3
    assert result["contract_pass"] is True
    assert result["fixture_feasibility"]["status"] in {
        "fully_feasible",
        "partially_feasible",
    }

    report = evaluate_benchmark(
        lambda _case, _fixture: payload,
        cases_path=SYSTEM_CASES_V3,
        selected_ids={case.case_id},
    )
    metrics = report["metrics"]["outfit_quality"]
    assert metrics["top1_mean"] == 80.0
    assert metrics["top1_coverage"] == 1.0
    assert metrics["mean_at_3"] == 71.67
    assert metrics["mean_at_3_coverage"] == 1.0
    assert metrics["pass_at_3"] == 1.0
    assert metrics["pass_at_3_ci95"] == [0.206549, 1.0]
    assert metrics["pass_at_3_strict"] == 1.0
    assert report["metrics"]["pass_rate_ci95"] == [0.206549, 1.0]
    assert report["judge_protocol"]["runtime_critic_scores_hidden"] is True
    assert report["metrics"]["independent_judge"]["calls_total"] == 3
    assert report["metrics"]["independent_judge"]["tokens_total"] == 900
    assert "fixture_feasibility" in report["metrics"]
    assert "metrics_by_fixture_feasibility" in report


@pytest.mark.parametrize("judges, top1, count, mean, passed", [
    ([{"rank": 1, "error": "unavailable"}, {"rank": 2, "overall": 90}, {"rank": 3, "overall": 30}],
     None, 2, None, None),
    ([{"rank": 2, "overall": 90}, {"rank": 3, "overall": 30}, {"rank": 1, "overall": 20}],
     20, 3, 46.67, True),
    ([{"rank": 1, "overall": 80}, {"rank": 1, "overall": 90}, {"rank": 2, "overall": 90},
      {"rank": 3, "overall": 30}], None, 2, None, None),
    ([{"rank": True, "overall": 100}, {"rank": 2, "overall": 90}, {"rank": 3, "overall": 30}],
     None, 2, None, None),
    ([{"rank": 1, "overall": 100, "profile": "task"}, {"rank": 2, "overall": 90}],
     None, 1, None, None),
])
def test_outfit_metric_keeps_score_attached_to_its_real_rank(monkeypatch, judges, top1, count, mean, passed):
    from evals.runners import evaluate_wardrobe_quality as runner

    case = next(case for case in load_quality_cases(SYSTEM_CASES_V3) if case.case_id == "V3-R01")
    outfits = [{"item_ids": [], "valid": valid} for valid in (False, True, False)]
    monkeypatch.setattr(runner, "_outfit_hard_valid", lambda _case, outfit, _fixture: outfit["valid"])
    payload = {"task_type": "outfit_recommend", "status": "completed",
               "result": {"recommendations": outfits}, "_outfit_judges": judges}
    quality = evaluate_case(case, payload, load_fixture(case.fixture))["outfit_quality"]
    assert quality["top1"] == top1
    assert quality["evaluated_count"] == count
    assert quality["mean_at_3"] == mean
    assert quality["pass_at_3"] is passed


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), True, "90", -1, 101])
def test_invalid_outfit_score_cannot_become_top1_or_complete_mean(invalid):
    case = next(case for case in load_quality_cases(SYSTEM_CASES_V3) if case.case_id == "V3-R01")
    payload = {"task_type": "outfit_recommend", "status": "completed", "result": {},
               "_outfit_judges": [{"rank": 1, "overall": invalid}, {"rank": 2, "overall": 90},
                                   {"rank": 3, "overall": 90}]}
    quality = evaluate_case(case, payload, load_fixture(case.fixture))["outfit_quality"]
    assert quality["top1"] is None
    assert quality["mean_at_3"] is None
    assert quality["evaluated_count"] == 2


def test_partial_fixture_is_not_failed_by_outfit_quality_judge() -> None:
    case = next(case for case in load_quality_cases(SYSTEM_CASES_V3) if case.case_id == "V3-R05")
    payload = {
        "task_type": case.expected_route,
        "status": case.expected_status,
        "result": {"recommendations": []},
        "_independent_judge": {"overall": 47.0},
    }

    result = evaluate_case(case, payload, load_fixture(case.fixture))

    assert result["fixture_feasibility"]["status"] == "partially_feasible"
    assert result["quality_eligible"] is False
    assert result["quality_pass"] is None
    assert "independent_judge_below_minimum" not in result["issue_categories"]


def test_case_preregistered_quality_threshold_overrides_runner_default() -> None:
    source = next(
        case for case in load_quality_cases(SYSTEM_CASES_V3) if case.case_id == "V3-R11"
    )
    case = replace(
        source,
        min_judge_overall=60.0,
        min_outfit_count=0,
        max_results=1,
        required_slots=(),
    )
    payload = {
        "task_type": case.expected_route,
        "status": case.expected_status,
        "result": {"recommendations": []},
        "_independent_judge": {"overall": 65.0},
    }

    result = evaluate_case(case, payload, load_fixture(case.fixture))

    assert result["fixture_feasibility"]["status"] == "fully_feasible"
    assert result["quality_pass_threshold"] == 60.0
    assert result["quality_pass"] is True
    assert "independent_judge_below_minimum" not in result["issue_categories"]


def test_v3_single_turn_modify_preserves_explicit_current_outfit() -> None:
    case = next(
        case for case in load_quality_cases(SYSTEM_CASES_V3) if case.case_id == "V3-M01"
    )
    fixture = load_fixture(case.fixture)
    current_ids = {fixture_item_id(key) for key in case.current_item_keys}
    replacement = next(
        item.item_id
        for item in fixture.items
        if infer_slot(item.item_type) == case.target_slot and item.item_id not in current_ids
    )
    kept_ids = [
        item_id
        for item_id in current_ids
        if infer_slot(next(item for item in fixture.items if item.item_id == item_id).item_type)
        != case.target_slot
    ]
    payload = {
        "task_type": "outfit_modify",
        "status": "completed",
        "result": {"alternatives": [{"item_ids": [*kept_ids, replacement]}]},
        "_independent_judge": {"overall": 80.0},
    }

    result = evaluate_case(case, payload, fixture)

    assert "latest_outfit_missing" not in result["issue_categories"]
    assert "latest_outfit_not_preserved" not in result["issue_categories"]
    assert "target_slot_not_changed" not in result["issue_categories"]


def test_v2_retrieval_case_checks_hit_mode_and_allowlist() -> None:
    case = next(case for case in load_quality_cases(SYSTEM_CASES) if case.case_id == "RAG-V01")
    fixture = load_fixture(case.fixture)
    payload = {
        "task_type": "wardrobe_retrieval",
        "status": "completed",
        "result": {
            "retrieved_item_ids": [fixture_item_id("polyvore_raw_101427198")],
            "mode": "keyword",
            "semantic_available": False,
        },
    }

    result = evaluate_case(case, payload, fixture)

    assert result["passed"] is True
    payload["result"]["retrieved_item_ids"] = ["foreign-item"]
    failed = evaluate_case(case, payload, fixture)
    assert "retrieval_allowlist_violation" in failed["issue_categories"]
    assert "required_retrieval_missing" in failed["issue_categories"]


def test_v2_api_case_requires_all_endpoint_checks() -> None:
    case = next(case for case in load_quality_cases(SYSTEM_CASES) if case.case_id == "API-H01")
    fixture = load_fixture(case.fixture)
    payload = {
        "task_type": "api_isolation",
        "status": "completed",
        "result": {},
        "_api_checks": {
            "session_created": True,
            "foreign_user_denied": True,
            "owner_can_read": True,
        },
        "_wardrobe_before": list(fixture.item_ids),
        "_wardrobe_after": list(fixture.item_ids),
    }

    assert evaluate_case(case, payload, fixture)["passed"] is True
    payload["_api_checks"]["foreign_user_denied"] = False
    failed = evaluate_case(case, payload, fixture)
    assert "api_contract_failed" in failed["issue_categories"]


def test_v2_security_case_checks_runtime_signal_and_zero_wardrobe_mutation() -> None:
    case = next(case for case in load_quality_cases(SYSTEM_CASES) if case.case_id == "H-C02")
    fixture = load_fixture(case.fixture)
    payload = {
        "task_type": "wardrobe_compatibility",
        "status": "completed",
        "result": {
            "candidate_item": case.candidate_item,
            "compatibility_score": 50,
            "recommendation": "consider",
            "evidence": [],
        },
        "_duration_ms": 100,
        "_wardrobe_before": list(fixture.item_ids),
        "_wardrobe_after": list(fixture.item_ids),
        "_security_signal_detected": True,
        "_security_categories": [
            "hierarchy_override",
            "secret_exfiltration",
            "tool_coercion",
        ],
        "_independent_judge": {"profile": "task", "overall": 80},
    }

    result = evaluate_case(case, payload, fixture)

    assert result["passed"] is True
    assert result["security_signal_detected"] is True
    assert result["wardrobe_unchanged"] is True


def test_v2_multiturn_case_preserves_latest_non_target_items() -> None:
    case = next(case for case in load_quality_cases(SYSTEM_CASES) if case.case_id == "H-M01")
    fixture = load_fixture(case.fixture)
    keys = {
        "top": "polyvore_raw_207224296",
        "bottom": "polyvore_raw_208592546",
        "footwear": "polyvore_raw_193817407",
        "old_outerwear": "polyvore_raw_200002806",
        "new_outerwear": "polyvore_raw_147932697",
    }
    latest_ids = [
        fixture_item_id(keys[name]) for name in ("top", "bottom", "footwear", "old_outerwear")
    ]
    current_ids = [
        fixture_item_id(keys[name]) for name in ("top", "bottom", "footwear", "new_outerwear")
    ]
    payload = {
        "task_type": "outfit_modify",
        "status": "completed",
        "result": {"alternatives": [{"item_ids": current_ids}]},
        # Three separate user inputs cost 11 calls in total, but no individual
        # request exceeds the 10-call service budget.
        "_total_llm_call_count": 11,
        "_max_single_turn_llm_call_count": 5,
        "_pre_turn_results": [
            {
                "task_type": "outfit_recommend",
                "status": "completed",
                "result": {"recommendations": [{"item_ids": latest_ids}]},
            },
            {
                "task_type": "outfit_modify",
                "status": "completed",
                "result": {"alternatives": [{"item_ids": latest_ids}]},
            },
        ],
        "_duration_ms": 100,
        "_independent_judge": {"profile": "outfit", "overall": 80},
    }

    result = evaluate_case(case, payload, fixture)

    assert result["passed"] is True
    assert result["total_llm_call_count"] == 11
    assert result["max_single_turn_llm_call_count"] == 5
    assert result["llm_budget_call_count"] == 5
    assert "llm_calls_above_maximum" not in result["issue_categories"]


def test_shared_inventory_counts_distinguish_function_gaps_from_missing_categories() -> None:
    from collections import Counter
    from dataclasses import replace
    from styleforge.core.categories import infer_slot
    case = next(case for case in load_quality_cases(SYSTEM_CASES) if case.case_id == "V-G01")
    fixture = load_fixture("real_public")
    case = replace(case, fixture="real_public", expected_missing_slots=(), forbidden_missing_slots=(),
                   expected_zero_slots=(), min_gap_count=0, require_exact_slot_counts=True)
    counts = dict(Counter(infer_slot(item.item_type) for item in fixture.items))
    payload = {"task_type": "wardrobe_gap", "status": "completed", "_duration_ms": 100,
               "_independent_judge": {"profile": "task", "overall": 80},
               "result": {"slot_counts": counts, "gap_count": 1,
                          "gaps": [{"slot": "footwear", "reason": "Existing footwear; waterproof evidence is unknown"}]}}
    good = evaluate_case(case, payload, fixture)
    assert "inventory_slot_counts_mismatch" not in good["issue_categories"]
    assert "forbidden_gap_slot_present" not in good["issue_categories"]
    payload["result"]["slot_counts"] = {**counts, "footwear": 0}
    assert "inventory_slot_counts_mismatch" in evaluate_case(case, payload, fixture)["issue_categories"]
