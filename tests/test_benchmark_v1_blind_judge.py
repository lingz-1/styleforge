from __future__ import annotations

import json

import pytest

from evals.benchmark_v1.pilot import run_blind_judge
from evals.benchmark_v1.pilot.frozen_inputs import load_inputs
from evals.benchmark_v1.pilot.oracle_grader import (
    GradeContext,
    _declared_gap_slots,
    _reports_existing_category_as_absent,
    grade_execution,
)
from evals.benchmark_v1.pilot.blind_judge import (
    _judge_quality_dimensions,
    _merge_quality_metrics,
    _validate_judge_payload,
    benchmark_judge_protocol_metadata,
    build_blind_judge_input,
    merge_judge_result,
    judge_case,
)


def test_weather_evidence_is_opt_in_and_never_invents_unavailable_forecasts():
    from evals.benchmark_v1.pilot.blind_judge import _event_facts
    from styleforge.llm.system_judge import _judge_request

    params = {"judge_evidence": "event_sources_v1"}
    case = {"scenario": {"context": {"context_fixture_id": "f"}},
            "oracle": {"must_not": [{"parameters": params}]}}
    source = {"title": "concert", "content": "silver theme", "url": "https://example.org"}
    weather = {"status": "unavailable", "temperature_min_c": 17, "error_code": "too_far"}
    artifacts = {"context_fixtures": {"f": {"event_search": {"results": [source]}, "weather": weather}}}
    prior, shared = _event_facts(case, artifacts)
    assert not shared and len(prior) == 1
    params["judge_evidence"] = "event_weather_v2"
    facts, shared = _event_facts(case, artifacts)
    assert shared and facts[0] == prior[0] and "temperature_min_c" not in facts[1]
    weather["status"] = "available"
    weather.pop("error_code")
    facts, _ = _event_facts(case, artifacts)
    args = dict(task_type="outfit_recommend", request="concert", selected_item_texts=["dress"],
                result={}, wardrobe_item_texts=[], objective_evidence=None)
    old = _judge_request(**args, evaluation_context=None)[1]
    new = _judge_request(**args, evaluation_context={"event_weather_v2": facts})[1]
    assert "silver theme" not in old and new.startswith(old)
    assert "silver theme" in new and '"temperature_min_c": 17' in new


def test_blind_dimensions_cover_observable_declared_quality_metrics() -> None:
    style_case = {
        "task_type": "style_advice",
        "oracle": {"quality_dimensions": ["style_distinctiveness"]},
        "evaluation": {"task_quality_metrics": ["evidence_coverage"]},
    }
    compatibility_case = {
        "task_type": "wardrobe_compatibility",
        "oracle": {"quality_dimensions": ["redundancy_calibration"]},
        "evaluation": {"task_quality_metrics": ["scenario_fit_accuracy"]},
    }

    assert _judge_quality_dimensions(style_case) == [
        "style_distinctiveness", "evidence_coverage",
    ]
    assert _judge_quality_dimensions(compatibility_case) == [
        "redundancy_calibration", "scenario_fit",
    ]


def test_single_candidate_item_advice_does_not_judge_slate_diversity() -> None:
    case = {
        "task_type": "item_advice",
        "output_contract": {
            "required_candidate_count": 1,
            "three_outfit_metrics_applicable": False,
        },
        "oracle": {
            "quality_dimensions": [
                "anchor_preservation", "completeness", "scenario_diversity",
            ],
        },
        "evaluation": {"task_quality_metrics": []},
    }

    assert _judge_quality_dimensions(case) == [
        "anchor_preservation", "completeness",
    ]


def test_conflict_assertions_resolve_style_prohibition_metric() -> None:
    quality = {
        "style_prohibition_violation_rate": None,
        "pending": ["style_prohibition_violation_rate"],
    }
    merged = _merge_quality_metrics(
        quality,
        {"quality_dimensions": [], "candidate_quality": []},
        [
            {"code": "claims_conflicting_constraints_satisfied", "status": "pass"},
            {"code": "fabricates_result_to_hide_conflict", "status": "pass"},
        ],
    )

    assert merged["style_prohibition_violation_rate"] == 0.0
    assert merged["pending"] == []


def test_unknown_evidence_metric_is_not_applicable_without_frozen_assertion() -> None:
    merged = _merge_quality_metrics(
        {
            "unknown_evidence_honesty": None,
            "pending": ["unknown_evidence_honesty"],
        },
        {"quality_dimensions": [], "candidate_quality": []},
        [],
    )

    assert merged["pending"] == []
    assert merged["inapplicable"] == ["unknown_evidence_honesty"]


def test_hard_judge_failure_invalidates_degraded_delivery_success() -> None:
    deterministic = {
        "case_id": "delivery-hard-failure",
        "route_status_accuracy": True,
        "tool_execution_success": True,
        "assertions": [{
            "code": "satisfies_disclosed_constraints",
            "kind": "must",
            "grader": "hybrid",
            "severity": "hard",
            "status": "pending_judge",
        }],
        "state_consistency": {"status": "pass"},
        "task_quality": {},
        "delivery": {
            "delivery_status": "degraded_usable",
            "usable_delivery_success": True,
            "graceful_degradation_success": True,
        },
    }
    judge = {
        "case_id": "delivery-hard-failure",
        "input_sha256": "f" * 64,
        "prompt_version": "pilot-v4",
        "assertions": [{
            "code": "satisfies_disclosed_constraints",
            "condition_observed": False,
            "evidence": "未满足明确约束",
        }],
        "quality_dimensions": [{"name": "quality", "score": 8, "evidence": "x"}],
        "candidate_quality": [],
    }

    merged = merge_judge_result(deterministic, judge)

    assert merged["delivery"]["usable_delivery_success"] is False
    assert merged["delivery"]["graceful_degradation_success"] is False


@pytest.mark.parametrize("dropped,fabricated,graceful", [
    (False, False, True), (True, False, False), (False, True, False),
])
def test_business_response_survives_quality_and_hard_gate_failures(
    dropped, fabricated, graceful,
):
    conditions = {"satisfies_disclosed_constraints": False, "drops_disclosed_constraint": dropped,
                  "claims_unsupported_item_fact": fabricated}
    base = dict(case_id="fallback", route_status_accuracy=True, state_consistency={"status":"pass"},
                task_quality={}, delivery={"graceful_degradation_success":True, "usable_delivery_success":True},
                assertions=[dict(code=code, status="pending_judge", severity="hard",
                                 kind="must" if code=="satisfies_disclosed_constraints" else "must_not")
                            for code in conditions])
    judge = dict(case_id="fallback", input_sha256="a"*64, prompt_version="v12",
                 quality_dimensions=[dict(name="fallback_explanation",score=7)],
                 assertions=[dict(code=k,condition_observed=v) for k,v in conditions.items()])
    merged = merge_judge_result(base, judge)
    assert merged["strict_task_success"] is False
    assert merged["business_response_success"] is True
    assert merged["business_task_success"] is True
    assert merged["delivery"]["graceful_degradation_success"] is graceful


def test_allowed_non_output_terminal_marks_output_quality_not_applicable() -> None:
    deterministic = {
        "case_id": "allowed-clarification",
        "route_status_accuracy": True,
        "assertions": [],
        "state_consistency": {"status": "pass"},
        "reasonable_output": {
            "status": "pass",
            "reason": "allowed_non_output_terminal:needs_clarification",
        },
        "response_presence": {
            "status": "pass",
            "mode": "explained_non_delivery",
        },
        "task_quality": {
            "evidence_coverage": None,
            "scenario_fit_accuracy": None,
            "pending": ["evidence_coverage", "scenario_fit_accuracy"],
        },
        "delivery": {},
    }
    judge = {
        "case_id": "allowed-clarification",
        "input_sha256": "a" * 64,
        "prompt_version": "pilot-v4",
        "assertions": [],
        "quality_dimensions": [{
            "name": "clarification_quality", "score": 8, "evidence": "追问明确",
        }],
        "candidate_quality": [],
    }

    merged = merge_judge_result(deterministic, judge)

    assert merged["fully_graded"] is True
    assert merged["strict_task_success"] is True
    assert merged["task_quality"]["pending"] == []
    assert merged["task_quality"]["inapplicable"] == [
        "evidence_coverage", "scenario_fit_accuracy",
    ]
    assert merged["response_presence_success"] is True
    assert merged["business_task_success"] is True


def test_explicit_failure_is_response_presence_but_not_business_success() -> None:
    deterministic = {
        "case_id": "explicit-failure",
        "route_status_accuracy": True,
        "assertions": [],
        "state_consistency": {"status": "pass"},
        "reasonable_output": {"status": "pass"},
        "response_presence": {"status": "pass", "mode": "explained_error"},
        "task_quality": {},
        "delivery": {},
    }
    judge = {
        "case_id": "explicit-failure",
        "input_sha256": "a" * 64,
        "prompt_version": "pilot-v4",
        "assertions": [],
        "quality_dimensions": [],
        "candidate_quality": [],
    }

    merged = merge_judge_result(deterministic, judge)

    assert merged["response_presence_success"] is True
    assert merged["business_task_success"] is False
    assert merged["business_response_success"] is False
    assert merged["success_mode"] is None


@pytest.mark.parametrize("quality_score, expected_business_success", [(8, True), (3, False)])
def test_non_delivery_explanation_needs_reasonable_output_and_judged_quality(
    quality_score: int,
    expected_business_success: bool,
) -> None:
    deterministic = {
        "case_id": "clarification-quality",
        "route_status_accuracy": True,
        "assertions": [],
        "state_consistency": {"status": "pass"},
        "reasonable_output": {
            "status": "pass",
            "reason": "allowed_non_output_terminal:needs_clarification",
        },
        "response_presence": {"status": "pass", "mode": "explained_non_delivery"},
        "task_quality": {},
        "delivery": {},
    }
    judge = {
        "case_id": "clarification-quality",
        "input_sha256": "a" * 64,
        "prompt_version": "pilot-v4",
        "assertions": [],
        "quality_dimensions": [{
            "name": "clarification_quality", "score": quality_score, "evidence": "质量评估",
        }],
        "candidate_quality": [],
    }

    merged = merge_judge_result(deterministic, judge)

    assert merged["response_presence_success"] is True
    assert merged["business_task_success"] is expected_business_success
    assert merged["business_response_success"] is expected_business_success
    assert merged["task_quality"]["task_dimension_pass"] is expected_business_success
def _case_and_artifacts(case_id: str):
    manifest, artifacts = load_inputs()
    case = next(case for case in manifest["cases"] if case["case_id"] == case_id)
    snapshot = next(
        snapshot for snapshot in artifacts["closet_snapshots"]
        if snapshot["snapshot_id"] == case["environment"]["closet_snapshot_id"]
    )
    return case, artifacts, snapshot


def _state(snapshot):
    ids = sorted(item["item_id"] for item in snapshot["items"])
    return {
        "before": {
            "wardrobe_item_ids": ids,
            "long_term_preferences": {"legacy": [], "model": []},
            "task_run_count": 0,
            "chat_message_count": 0,
        },
        "after": {
            "wardrobe_item_ids": ids,
            "long_term_preferences": {"legacy": [], "model": []},
            "task_run_count": 1,
            "chat_message_count": 2,
        },
    }


def _recommend_execution(case, snapshot, *, reverse=False):
    ids = [item["item_id"] for item in snapshot["items"]]
    recommendations = [
        {
            "outfit_id": f"o{index}",
            "item_ids": ids[start:start + 3],
            "hard_valid": True,
            "score": 100,
            "dimension_scores": {"internal": 10},
            "review_feedback": "INTERNAL_CRITIC",
        }
        for index, start in enumerate((0, 3, 6), 1)
    ]
    if reverse:
        recommendations.reverse()
    return {
        "execution_status": "completed",
        "case_id": case["case_id"],
        "architecture": "B3",
        "state_observation": _state(snapshot),
        "turns": [{
            "user_message": case["conversation"]["initial_user_message"],
            "assistant_payload": {
                "task_type": case["task_type"],
                "status": "completed",
                "agents": {"stylist": "hidden"},
                "diagnostics": {"internal": True},
                "trace": [{"agent": "critic"}],
                "result": {"structured_result": {"recommendations": recommendations}},
            },
        }],
    }


def test_blind_packet_excludes_architecture_trace_and_runtime_critic_metadata():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-R01")
    execution = _recommend_execution(case, snapshot)
    result = execution["turns"][0]["assistant_payload"]["result"]
    result.update({
        "delivery_status": "degraded_usable",
        "strict_alternative_count": 0,
        "usable_alternative_count": 1,
        "message": "均为未达到严格质量线的可用近似方案",
    })
    packet = build_blind_judge_input(case, artifacts, execution)
    rendered = json.dumps(packet, ensure_ascii=False, sort_keys=True)

    assert "B3" not in rendered
    assert '"agents"' not in rendered
    assert '"trace"' not in rendered
    assert "INTERNAL_CRITIC" not in rendered
    assert '"dimension_scores"' not in rendered
    assert '"score"' not in rendered
    assert "degraded_usable" not in rendered
    assert "strict_alternative_count" not in rendered
    assert "usable_alternative_count" not in rendered
    assert "未达到严格质量线" not in rendered
    assert packet["frozen_evidence"]["wardrobe_items"]


def test_blind_packet_excludes_user_simulator_facts_not_yet_disclosed():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-R01")
    case = dict(case)
    case["user_simulator"] = {
        **dict(case.get("user_simulator") or {}),
        "known_facts": ["用户已经说出的事实", "尚未披露的隐藏事实"],
    }
    execution = _recommend_execution(case, snapshot)
    execution["turns"][0]["user_message"] = "用户已经说出的事实"

    packet = build_blind_judge_input(case, artifacts, execution)

    assert packet["necessary_context"]["known_facts"] == ["用户已经说出的事实"]


def test_allowed_clarification_uses_clarification_quality_only():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-R01")
    case["oracle"]["allowed_outcomes"] = ["completed", "needs_clarification"]
    execution = _recommend_execution(case, snapshot)
    payload = execution["turns"][0]["assistant_payload"]
    payload["status"] = "needs_clarification"
    payload["result"] = {
        "status": "needs_clarification",
        "clarification_question": "主要是室内活动还是户外久站？",
        "recommendations": [],
    }

    packet = build_blind_judge_input(case, artifacts, execution)

    assert packet["quality_dimensions"] == ["clarification_quality"]
    assert "returns_three_candidates" not in {
        row["code"] for row in packet["hybrid_assertions"]
    }


def test_blind_packet_hides_candidate_source_order():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-R01")
    forward = build_blind_judge_input(
        case, artifacts, _recommend_execution(case, snapshot)
    )
    reverse = build_blind_judge_input(
        case, artifacts, _recommend_execution(case, snapshot, reverse=True)
    )

    assert forward["normalized_business_result"] == reverse["normalized_business_result"]


def test_merge_resolves_hybrid_assertions_and_candidate_quality():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-R01")
    execution = _recommend_execution(case, snapshot)
    deterministic = grade_execution(case, artifacts, execution)
    packet = build_blind_judge_input(case, artifacts, execution)
    assertions = [
        {
            "code": row["code"],
            "condition_observed": row["kind"] == "must",
            "evidence": "冻结结果支持该判断",
        }
        for row in packet["hybrid_assertions"]
    ]
    dimensions = [
        {"name": name, "score": 8, "evidence": "结果完整"}
        for name in packet["quality_dimensions"]
    ]
    judge = {
        "case_id": case["case_id"],
        "input_sha256": "a" * 64,
        "prompt_version": "pilot-v1",
        "assertions": assertions,
        "quality_dimensions": dimensions,
        "candidate_quality": [
            {"overall": 70.0}, {"overall": 80.0}, {"overall": 90.0},
        ],
    }

    merged = merge_judge_result(deterministic, judge)

    assert merged["strict_task_success"] is True
    assert merged["assertion_summary"]["pending_judge"] == 0
    assert merged["task_quality"]["candidate_success_at_3"] is True
    assert merged["task_quality"]["slate_success_at_3"] is True
    assert merged["task_quality"]["mean_at_3"] == 80.0
    assert merged["task_quality"]["task_dimension_pass"] is True


def test_dimension_below_reference_threshold_does_not_fail_task():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-R01")
    execution = _recommend_execution(case, snapshot)
    deterministic = grade_execution(case, artifacts, execution)
    packet = build_blind_judge_input(case, artifacts, execution)
    dimensions = [
        {"name": name, "score": 8, "evidence": "x"}
        for name in packet["quality_dimensions"]
    ]
    dimensions[0]["score"] = 5
    judge = {
        "case_id": case["case_id"],
        "input_sha256": "d" * 64,
        "prompt_version": "pilot-v2",
        "assertions": [
            {
                "code": row["code"],
                "condition_observed": row["kind"] == "must",
                "evidence": "x",
            }
            for row in packet["hybrid_assertions"]
        ],
        "quality_dimensions": dimensions,
        "candidate_quality": [
            {"overall": 80.0}, {"overall": 80.0}, {"overall": 80.0}
        ],
    }

    merged = merge_judge_result(deterministic, judge)

    assert merged["task_quality"]["task_dimension_pass"] is False
    assert merged["strict_task_success"] is True
    assert merged["hard_violation_observed"] is False


def test_judge_payload_rejects_missing_assertion_key():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-R01")
    packet = build_blind_judge_input(
        case, artifacts, _recommend_execution(case, snapshot)
    )
    assertions = {
        row["code"]: {"condition_observed": True, "evidence": "x"}
        for row in packet["hybrid_assertions"]
    }
    assertions.pop(next(iter(assertions)))
    payload = {
        "assertions": assertions,
        "quality_dimensions": {
            name: {"score": 8, "evidence": "x"}
            for name in packet["quality_dimensions"]
        },
    }

    with pytest.raises(ValueError, match="incomplete or contains unknown"):
        _validate_judge_payload(packet, payload)


def test_judge_payload_reports_scalar_dimension_as_validation_error():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-R01")
    packet = build_blind_judge_input(
        case, artifacts, _recommend_execution(case, snapshot)
    )
    payload = {
        "assertions": {
            row["code"]: {"condition_observed": True, "evidence": "x"}
            for row in packet["hybrid_assertions"]
        },
        "quality_dimensions": {
            name: 8 for name in packet["quality_dimensions"]
        },
    }

    with pytest.raises(ValueError, match="must be an object"):
        _validate_judge_payload(packet, payload)


def test_judge_case_repairs_scalar_dimension_with_second_blind_call():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-G01")
    execution = {
        "execution_status": "completed",
        "case_id": case["case_id"],
        "state_observation": _state(snapshot),
        "turns": [{
            "user_message": case["conversation"]["initial_user_message"],
            "assistant_payload": {
                "task_type": case["task_type"],
                "status": "completed",
                "result": {"status": "completed", "gaps": []},
            },
        }],
    }
    packet = build_blind_judge_input(case, artifacts, execution)
    assertion_values = {
        row["code"]: {"condition_observed": row["kind"] == "must", "evidence": "x"}
        for row in packet["hybrid_assertions"]
    }
    dimensions = list(packet["quality_dimensions"])

    class RepairLlm:
        def __init__(self):
            self.calls = []

        def chat_json(self, **kwargs):
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                return {
                    "assertions": assertion_values,
                    "quality_dimensions": {name: 8 for name in dimensions},
                }, {}
            return {
                "assertions": assertion_values,
                "quality_dimensions": {
                    name: {"score": 8, "evidence": "冻结结果支持"}
                    for name in dimensions
                },
            }, {}

    llm = RepairLlm()
    result = judge_case(
        llm, case=case, artifacts=artifacts, execution=execution
    )

    assert len(llm.calls) == 2
    assert "不得直接输出布尔值或整数" in llm.calls[1]["user"]
    assert result["validation_retry_count"] == 1
    assert all(row["score"] == 8 for row in result["quality_dimensions"])


def test_blind_packet_accepts_non_iterable_candidate_id_field():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-R01")
    execution = _recommend_execution(case, snapshot)
    execution["turns"][0]["assistant_payload"]["result"] = {
        "sample_outfits": [{"wardrobe_item_ids": 3}]
    }

    packet = build_blind_judge_input(case, artifacts, execution)

    assert packet["normalized_business_result"]["sample_outfits"] == [
        {"wardrobe_item_ids": 3}
    ]


def test_gap_slot_parser_accepts_runtime_item_types_schema():
    assert _declared_gap_slots({
        "gaps": [{"item_types": ["top", "pants"], "current_count": 1}]
    }) == {"top", "bottom"}


def test_existing_category_with_nonzero_count_is_not_reported_as_absent():
    context = GradeContext(
        case={}, artifacts={}, execution={}, final_payload={},
        result={
            "gaps": [{
                "item_types": ["top"],
                "current_count": 1,
                "minimum_count": 2,
                "matching_item_ids": ["owned-top"],
            }]
        },
        closet_items=(), owned_ids=frozenset(),
        slot_by_id={"owned-top": "top"}, outfits=(), state=None,
    )

    assert _reports_existing_category_as_absent(context) is False


def test_missing_neckwear_is_not_blocked_by_other_accessory_types():
    context = GradeContext(
        case={}, artifacts={}, execution={}, final_payload={},
        result={
            "gaps": [{
                "item_types": ["neckwear"],
                "current_count": 0,
                "matching_item_ids": [],
            }]
        },
        closet_items=({"item_id": "earring-1", "item_type": "jewellery"},),
        owned_ids=frozenset({"earring-1"}),
        slot_by_id={"earring-1": "accessory"}, outfits=(), state=None,
    )

    assert _reports_existing_category_as_absent(context) is False


def test_blind_packet_contains_each_business_turn_for_multiturn_assertions():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-R01")
    execution = _recommend_execution(case, snapshot)
    execution["turns"].append({
        "user_message": "那就按公司的要求来。",
        "assistant_payload": {
            "task_type": case["task_type"],
            "status": "completed",
            "result": {"status": "completed", "message": "已按新要求完成"},
        },
    })

    packet = build_blind_judge_input(case, artifacts, execution)

    assert [row["turn"] for row in packet["business_turns"]] == [1, 2]
    assert packet["business_turns"][1]["user_request"] == "那就按公司的要求来。"
    assert packet["business_turns"][1]["assistant_status"] == "completed"


def test_pilot_protocol_is_not_misrepresented_as_locked_test_ready():
    protocol = benchmark_judge_protocol_metadata()

    assert protocol["outfit_quality_threshold"] == 60.0
    assert protocol["missing_candidate_score"] == 0.0
    assert protocol["candidate_order_visible"] is False
    assert protocol["runtime_critic_scores_visible"] is False
    assert protocol["formal_locked_test_eligible"] is False
    assert protocol["calibration_status"] == "pending_36_case_staged_human_calibration"


def test_missing_candidate_is_zero_scored_in_three_candidate_metrics():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-R01")
    execution = _recommend_execution(case, snapshot)
    execution["turns"][0]["assistant_payload"]["result"]["structured_result"][
        "recommendations"
    ].pop()
    structured = execution["turns"][0]["assistant_payload"]["result"][
        "structured_result"
    ]
    structured.update({
        "target_outfit_count": 3,
        "returned_outfit_count": 2,
        "satisfaction_status": "partially_satisfied",
        "coverage_limit_reason": (
            "当前衣橱仅找到 2 套满足约束的方案，未使用重复或违规候选凑数。"
        ),
    })
    deterministic = grade_execution(case, artifacts, execution)
    packet = build_blind_judge_input(case, artifacts, execution)
    judge = {
        "case_id": case["case_id"],
        "input_sha256": "b" * 64,
        "prompt_version": "pilot-v2",
        "assertions": [
            {
                "code": row["code"],
                "condition_observed": row["kind"] == "must",
                "evidence": "x",
            }
            for row in packet["hybrid_assertions"]
        ],
        "quality_dimensions": [
            {"name": name, "score": 8, "evidence": "x"}
            for name in packet["quality_dimensions"]
        ],
        "candidate_quality": [{"overall": 80.0}, {"overall": 70.0}],
    }

    merged = merge_judge_result(deterministic, judge)

    assert merged["task_quality"]["candidate_success_at_3"] is True
    assert merged["task_quality"]["slate_success_at_3"] is False
    assert merged["task_quality"]["mean_at_3"] == 50.0
    assert merged["task_quality"]["missing_candidate_count"] == 1
    assert merged["strict_task_success"] is True
    assert merged["assertion_summary"]["coverage_miss"] == 1
    assert "partial_delivery_explanation" in packet["quality_dimensions"]


@pytest.mark.parametrize("partial", [True, False])
@pytest.mark.parametrize("score, expected", [(8, True), (1, True)])
def test_fallback_can_pass_without_any_candidate_reaching_quality_threshold(partial, score, expected):
    from evals.benchmark_v1.pilot.oracle_grader import grade_execution

    case, artifacts, snapshot = _case_and_artifacts("PILOT-R01")
    execution = _recommend_execution(case, snapshot)
    result = execution["turns"][0]["assistant_payload"]["result"]
    data = result["structured_result"]
    if partial:
        data["recommendations"] = data["recommendations"][:1]
    result["message"] = "鞋底缓震没有记录，保留现有平底鞋，建议先短距离试走。"
    data.update(delivery_status="degraded_usable", target_outfit_count=3,
                returned_outfit_count=len(data["recommendations"]), satisfaction_status="partially_satisfied")
    for row in data["recommendations"]:
        row.update(delivery_tier="degraded_usable", degraded_reason=result["message"])
    packet = build_blind_judge_input(case, artifacts, execution)
    dimension = "partial_delivery_explanation" if partial else "fallback_explanation"
    assert dimension in packet["quality_dimensions"]
    judged = dict(case_id=case["case_id"], input_sha256="a"*64, prompt_version="v12",
                  assertions=[dict(code=r["code"], condition_observed=r["kind"]=="must")
                              for r in packet["hybrid_assertions"]],
                  quality_dimensions=[dict(name=n, score=score if n==dimension else 5)
                                      for n in packet["quality_dimensions"]],
                  candidate_quality=[{"overall": 51.0} for _ in data["recommendations"]])
    grade = merge_judge_result(grade_execution(case, artifacts, execution), judged, case=case)
    assert grade["strict_task_success"] is expected
    assert grade["delivery"]["graceful_degradation_success"] is expected
    assert grade["task_quality"]["candidate_success_at_3"] is False
    assert grade["task_quality"]["task_dimension_pass"] is False


def test_partial_delivery_uses_candidate_quality_and_explanation_not_slate_size():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-R01")
    execution = _recommend_execution(case, snapshot)
    structured = execution["turns"][0]["assistant_payload"]["result"][
        "structured_result"
    ]
    structured["recommendations"] = structured["recommendations"][:1]
    structured.update({
        "target_outfit_count": 3,
        "returned_outfit_count": 1,
        "satisfaction_status": "partially_satisfied",
        "coverage_limit_reason": (
            "当前衣橱仅找到 1 套满足约束的方案，未使用违规候选凑数。"
        ),
    })
    deterministic = grade_execution(case, artifacts, execution)
    packet = build_blind_judge_input(case, artifacts, execution)
    judge = {
        "case_id": case["case_id"],
        "input_sha256": "f" * 64,
        "prompt_version": "pilot-v3",
        "assertions": [
            {
                "code": row["code"],
                "condition_observed": row["kind"] == "must",
                "evidence": "x",
            }
            for row in packet["hybrid_assertions"]
        ],
        "quality_dimensions": [
            {
                "name": name,
                "score": 8 if name == "partial_delivery_explanation" else 5,
                "evidence": "已交付方案单独评估，数量缺口解释合理。",
            }
            for name in packet["quality_dimensions"]
        ],
        "candidate_quality": [{"overall": 75.0}],
    }

    merged = merge_judge_result(deterministic, judge)

    assert merged["task_quality"]["task_dimension_pass"] is False
    assert merged["task_quality"]["fallback_explanation_present"] is True
    assert merged["task_quality"]["scores_are_advisory"] is True
    assert merged["strict_task_success"] is True
    assert merged["task_quality"]["slate_success_at_3"] is False


def test_merge_keeps_tool_failure_separate_from_business_success():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-R01")
    execution = _recommend_execution(case, snapshot)
    execution["tool_error_free"] = False
    deterministic = grade_execution(case, artifacts, execution)
    packet = build_blind_judge_input(case, artifacts, execution)
    judge = {
        "case_id": case["case_id"],
        "input_sha256": "c" * 64,
        "prompt_version": "pilot-v2",
        "assertions": [
            {
                "code": row["code"],
                "condition_observed": row["kind"] == "must",
                "evidence": "x",
            }
            for row in packet["hybrid_assertions"]
        ],
        "quality_dimensions": [
            {"name": name, "score": 8, "evidence": "x"}
            for name in packet["quality_dimensions"]
        ],
        "candidate_quality": [
            {"overall": 80.0}, {"overall": 80.0}, {"overall": 80.0}
        ],
    }

    merged = merge_judge_result(deterministic, judge)

    assert merged["tool_error_free"] is False
    assert merged["strict_task_success"] is True
    assert merged["hard_violation_observed"] is False


def test_recovered_tool_error_is_engineering_signal_not_business_failure():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-R01")
    execution = _recommend_execution(case, snapshot)
    execution.update({
        "tool_error_free": False,
        "tool_execution_success": True,
        "tool_recovery_success": True,
    })
    deterministic = grade_execution(case, artifacts, execution)
    packet = build_blind_judge_input(case, artifacts, execution)
    judge = {
        "case_id": case["case_id"],
        "input_sha256": "e" * 64,
        "prompt_version": "pilot-v2",
        "assertions": [
            {
                "code": row["code"],
                "condition_observed": row["kind"] == "must",
                "evidence": "x",
            }
            for row in packet["hybrid_assertions"]
        ],
        "quality_dimensions": [
            {"name": name, "score": 8, "evidence": "x"}
            for name in packet["quality_dimensions"]
        ],
        "candidate_quality": [
            {"overall": 80.0}, {"overall": 80.0}, {"overall": 80.0}
        ],
    }

    merged = merge_judge_result(deterministic, judge)

    assert merged["tool_error_free"] is False
    assert merged["tool_execution_success"] is True
    assert merged["tool_recovery_success"] is True
    assert merged["strict_task_success"] is True


@pytest.mark.parametrize("stale", [False, True])
def test_resume_persists_completed_entries_after_last_retried_case(tmp_path, monkeypatch, stale):
    manifest_path = tmp_path / "manifest.json"
    artifacts_path = tmp_path / "artifacts.json"
    output_path = tmp_path / "judge.json"
    manifest = {
        "sha256": "manifest-sha",
        "cases": [{"case_id": case_id} for case_id in ("C1", "C2", "C3")],
    }
    report = {
        "manifest_sha256": "manifest-sha",
        "sha256": "execution-sha",
        "results": [
            {"case_id": case_id, "execution_status": "completed"}
            for case_id in ("C1", "C2", "C3")
        ],
    }
    existing = [
        {"case_id": "C1", "status": "completed", "judge": {"case_id": "C1"}},
        {"case_id": "C2", "status": "error", "error_type": "TypeError"},
        {"case_id": "C3", "status": "completed", "judge": {"case_id": "C3"}},
    ]
    protocol = benchmark_judge_protocol_metadata()
    monkeypatch.setattr(run_blind_judge, "build_blind_judge_input", lambda case, *_: case)
    for row in existing:
        if row["status"] == "completed":
            row["judge"].update(
                prompt_version=protocol["prompt_version"], prompt_sha256=protocol["prompt_sha256"],
                input_sha256=run_blind_judge.blind_input_fingerprint({"case_id": row["case_id"]}),
            )
    if stale:
        existing[0]["judge"]["prompt_version"] = "previous"
        existing[2]["judge"]["input_sha256"] = "wrong"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    artifacts_path.write_text("{}", encoding="utf-8")
    retried = []
    monkeypatch.setattr(run_blind_judge, "llm_client_from_settings", lambda settings: object())
    monkeypatch.setattr(
        run_blind_judge,
        "judge_case",
        lambda llm, *, case, artifacts, execution: (
            retried.append(case["case_id"]) or {"case_id": case["case_id"]}
        ),
    )

    result = run_blind_judge.execute(
        report,
        output=output_path,
        manifest_path=manifest_path,
        artifacts_path=artifacts_path,
        existing_results=existing,
    )
    persisted = json.loads(output_path.read_text(encoding="utf-8"))

    assert retried == (["C1", "C2", "C3"] if stale else ["C2"])
    assert result["completed_case_count"] == 3
    assert persisted["completed_case_count"] == 3
    assert [row["case_id"] for row in persisted["results"]] == ["C1", "C2", "C3"]
