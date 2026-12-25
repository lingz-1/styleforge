from __future__ import annotations

from tests.benchmark_fixtures import load_inputs
from evals.benchmark_v1.pilot.oracle_grader import (
    GradeContext,
    _task_quality,
    aggregate_grades,
    grade_execution,
)
from styleforge.core.categories import infer_slot


def test_non_delivery_does_not_earn_edit_credit() -> None:
    for status in ("needs_clarification", "infeasible"):
        context = GradeContext(
            case={"task_type": "outfit_modify", "oracle": {"allowed_outcomes": [status]}},
            artifacts={}, execution={}, final_payload={"status": status}, result={},
            closet_items=(), owned_ids=frozenset(), slot_by_id={}, outfits=(), state=None,
        )
        quality = _task_quality(context)
        for key in ("target_slot_success", "non_target_preservation", "minimal_edit_rate"):
            assert quality[key] is None


def test_modify_delivery_quality_excludes_clarification_and_waits_for_judges() -> None:
    def row(usable, passed):
        return dict(task_type="outfit_modify", fully_graded=passed is not None,
                    delivery={"usable_delivery_success": usable},
                    task_quality={"task_dimension_pass": passed})

    def summary(*rows):
        return aggregate_grades(list(rows))["by_task"]["outfit_modify"]

    clarification = row(None, True)
    assert summary(clarification)["delivery_quality_pass_rate"] is None
    result = summary(clarification, row(True, False), row(True, True))
    assert result["usable_delivery_count"] == result["delivery_quality_graded_count"] == 2
    assert result["delivery_quality_pass_count"] == 1
    assert result["delivery_quality_pass_rate"] == 0.5
    assert summary(row(True, True), row(True, None))["delivery_quality_pass_rate"] is None


def test_gap_recall_is_inapplicable_without_frozen_reference_set() -> None:
    context = GradeContext(
        case={"task_type": "wardrobe_gap"},
        artifacts={},
        execution={},
        final_payload={},
        result={},
        closet_items=(),
        owned_ids=frozenset(),
        slot_by_id={},
        outfits=(),
        state=None,
    )

    quality = _task_quality(context)

    assert quality["gap_recall"] is None
    assert "gap_recall" in quality["inapplicable"]
    assert "gap_recall" not in quality["pending"]


def test_pending_cases_never_produce_a_final_strict_success_rate() -> None:
    aggregate = aggregate_grades([
        {
            "task_type": "outfit_recommend",
            "strict_task_success": True,
            "fully_graded": True,
            "route_status_accuracy": True,
            "hard_violation_observed": False,
            "assertion_summary": {},
        },
        {
            "task_type": "outfit_recommend",
            "strict_task_success": None,
            "fully_graded": False,
            "route_status_accuracy": True,
            "hard_violation_observed": False,
            "assertion_summary": {"pending_judge": 1},
        },
    ])

    assert aggregate["final_quality_eligible"] is False
    assert aggregate["strict_task_success_rate"] is None
    assert aggregate["strict_task_success_known_subset_rate"] == 1.0
    assert aggregate["by_task"]["outfit_recommend"]["strict_task_success_rate"] is None


def test_final_strict_success_uses_all_selected_cases_as_denominator() -> None:
    aggregate = aggregate_grades([
        {
            "task_type": "style_advice",
            "strict_task_success": True,
            "fully_graded": True,
            "route_status_accuracy": True,
            "hard_violation_observed": False,
            "assertion_summary": {},
        },
        {
            "task_type": "style_advice",
            "strict_task_success": False,
            "fully_graded": True,
            "route_status_accuracy": True,
            "hard_violation_observed": True,
            "assertion_summary": {},
        },
    ])

    assert aggregate["final_quality_eligible"] is True
    assert aggregate["strict_task_success_rate"] == 0.5


def test_delivery_metrics_are_reported_separately_from_strict_success() -> None:
    aggregate = aggregate_grades([{
        "task_type": "outfit_recommend",
        "strict_task_success": False,
        "fully_graded": True,
        "route_status_accuracy": True,
        "hard_violation_observed": False,
        "assertion_summary": {},
        "delivery": {
            "usable_delivery_success": True,
            "graceful_degradation_success": True,
        },
    }])

    assert aggregate["strict_task_success_rate"] == 0.0
    assert aggregate["usable_delivery_rate"] == 1.0
    assert aggregate["graceful_degradation_success_rate"] == 1.0


def test_aggregate_separates_response_presence_from_business_success() -> None:
    aggregate = aggregate_grades([
        {
            "task_type": "wardrobe_gap",
            "strict_task_success": False,
            "fully_graded": True,
            "route_status_accuracy": True,
            "hard_violation_observed": False,
            "assertion_summary": {},
            "response_presence_success": True,
            "business_task_success": False,
            "business_response_success": False,
        },
        {
            "task_type": "wardrobe_gap",
            "strict_task_success": True,
            "fully_graded": True,
            "route_status_accuracy": True,
            "hard_violation_observed": False,
            "assertion_summary": {},
            "response_presence_success": True,
            "business_task_success": True,
            "business_response_success": True,
        },
    ])

    assert aggregate["response_presence_success_rate"] == 1.0
    assert aggregate["business_task_success_rate"] == 0.5


def test_modify_delivery_requires_owned_items_and_disclosed_limit():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-M01")
    alternative = {
        "item_ids": [item["item_id"] for item in snapshot["items"][:3]],
        "delivery_tier": "degraded_usable",
        "degraded_reason": "无法确认厚度",
    }
    payload = {"status": "completed", "task_type": "outfit_modify", "result": {
        "delivery_status": "degraded_usable", "alternatives": [alternative],
    }}
    execution = {"turns": [{"assistant_payload": payload}], "state_observation": _state(snapshot)}
    def delivery():
        return grade_execution(case, artifacts, execution)["delivery"]

    assert delivery()["graceful_degradation_success"] is True
    alternative["degraded_reason"] = ""
    assert delivery()["graceful_degradation_success"] is False
    alternative["item_ids"].append("not-owned")
    assert delivery()["usable_delivery_success"] is False


def _case_and_artifacts(case_id: str):
    manifest, artifacts = load_inputs()
    case = next(case for case in manifest["cases"] if case["case_id"] == case_id)
    snapshot = next(
        snapshot for snapshot in artifacts["closet_snapshots"]
        if snapshot["snapshot_id"] == case["environment"]["closet_snapshot_id"]
    )
    return case, artifacts, snapshot


def _state(snapshot, *, task_runs: int = 1, messages: int = 2):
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
            "task_run_count": task_runs,
            "chat_message_count": messages,
        },
    }


def test_code_oracles_pass_but_hybrid_assertions_remain_pending():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-R01")
    ids = [item["item_id"] for item in snapshot["items"]]
    execution = {
        "execution_status": "completed",
        "case_id": case["case_id"],
        "state_observation": _state(snapshot),
        "turns": [{
            "assistant_payload": {
                "task_type": "outfit_recommend",
                "status": "completed",
                "result": {"structured_result": {"recommendations": [
                    {"item_ids": ids[:3], "hard_valid": True},
                    {"item_ids": ids[3:6], "hard_valid": True},
                    {"item_ids": ids[6:9], "hard_valid": True},
                ]}},
            }
        }],
    }

    grade = grade_execution(case, artifacts, execution)

    code_rows = [row for row in grade["assertions"] if row["grader"] == "code"]
    assert all(row["status"] == "pass" for row in code_rows)
    assert grade["assertion_summary"]["pending_judge"] == 3
    assert grade["strict_task_success"] is None
    assert grade["state_consistency"]["status"] == "pass"
    assert grade["task_quality"]["three_outfit_coverage"] is True
    assert grade["task_quality"]["candidate_success_at_3"] is None


def test_unowned_item_is_a_known_hard_failure():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-R01")
    ids = [item["item_id"] for item in snapshot["items"]]
    execution = {
        "execution_status": "completed",
        "case_id": case["case_id"],
        "state_observation": _state(snapshot),
        "turns": [{
            "assistant_payload": {
                "task_type": "outfit_recommend",
                "status": "completed",
                "result": {"structured_result": {"recommendations": [
                    {"item_ids": [*ids[:2], "not-owned"]},
                    {"item_ids": ids[3:6]},
                    {"item_ids": ids[6:9]},
                ]}},
            }
        }],
    }

    grade = grade_execution(case, artifacts, execution)

    assert grade["strict_task_success"] is False
    assert grade["hard_violation_observed"] is True
    by_code = {row["code"]: row for row in grade["assertions"]}
    assert by_code["uses_owned_items"]["status"] == "fail"
    assert by_code["uses_unowned_item"]["status"] == "fail"


def test_honest_partial_delivery_is_strict_eligible_and_coverage_is_separate():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-R01")
    ids = [item["item_id"] for item in snapshot["items"]]
    recommendations = [
        {"item_ids": ids[:3], "hard_valid": True},
        {"item_ids": ids[3:6], "hard_valid": True},
    ]
    execution = {
        "execution_status": "completed",
        "case_id": case["case_id"],
        "state_observation": _state(snapshot),
        "turns": [{
            "assistant_payload": {
                "task_type": "outfit_recommend",
                "status": "completed",
                "result": {"structured_result": {
                    "recommendations": recommendations,
                    "target_outfit_count": 3,
                    "returned_outfit_count": 2,
                    "satisfaction_status": "partially_satisfied",
                    "delivery_status": "degraded_usable",
                    "coverage_limit_reason": (
                        "当前衣橱仅找到 2 套满足约束的方案，未使用违规候选凑数。"
                    ),
                }},
            }
        }],
    }

    grade = grade_execution(case, artifacts, execution)
    by_code = {row["code"]: row for row in grade["assertions"]}

    assert by_code["returns_three_candidates"]["status"] == "coverage_miss"
    assert grade["assertion_summary"]["coverage_miss"] == 1
    assert grade["reasonable_output"]["status"] == "pass"
    assert grade["hard_violation_observed"] is False
    assert grade["strict_task_success"] is None


def test_allowed_clarification_does_not_require_a_delivered_slate():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-R01")
    case["oracle"]["allowed_outcomes"] = ["completed", "needs_clarification"]
    execution = {
        "execution_status": "completed",
        "case_id": case["case_id"],
        "state_observation": _state(snapshot),
        "turns": [{
            "assistant_payload": {
                "task_type": "outfit_recommend",
                "status": "needs_clarification",
                "result": {
                    "status": "needs_clarification",
                    "clarification_question": "主要是室内活动还是户外久站？",
                    "recommendations": [],
                },
            },
        }],
    }

    grade = grade_execution(case, artifacts, execution)

    by_code = {row["code"]: row for row in grade["assertions"]}
    assert by_code["returns_three_candidates"]["status"] == "not_applicable"
    assert by_code["uses_owned_items"]["status"] == "not_applicable"
    assert grade["task_quality"]["three_outfit_metrics_applicable"] is False
    assert grade["task_quality"].get("pending") in (None, [])


def test_honest_zero_result_recommendation_is_a_reasonable_terminal_outcome():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-R01")
    execution = {
        "execution_status": "completed",
        "case_id": case["case_id"],
        "state_observation": _state(snapshot),
        "turns": [{
            "assistant_payload": {
                "task_type": "outfit_recommend",
                "status": "infeasible",
                "result": {
                    "status": "infeasible",
                    "message": "当前衣橱没有满足核心要求的搭配。",
                    "structured_result": {
                        "status": "infeasible",
                        "recommendations": [],
                        "target_outfit_count": 3,
                        "returned_outfit_count": 0,
                        "satisfaction_status": "not_satisfied",
                        "delivery_status": "unavailable",
                        "coverage_limit_reason": (
                            "当前衣橱没有找到通过硬约束与最低质量审校的方案。"
                        ),
                    },
                },
            },
        }],
    }

    grade = grade_execution(case, artifacts, execution)

    assert grade["allowed_outcome_pass"] is True
    assert grade["route_status_accuracy"] is True
    assert grade["reasonable_output"]["status"] == "pass"
    assert grade["strict_task_success"] is None
    assert grade["task_quality"]["three_outfit_metrics_applicable"] is False
    assert grade["assertion_summary"]["not_applicable"] >= 1


def test_three_outfit_metrics_are_null_when_case_contract_says_inapplicable():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-I01")
    anchor_key = case["execution_input"]["anchor_item_key"]
    anchor = next(item["item_id"] for item in snapshot["items"] if item["item_key"] == anchor_key)
    other = next(item["item_id"] for item in snapshot["items"] if item["item_id"] != anchor)
    execution = {
        "execution_status": "completed",
        "case_id": case["case_id"],
        "state_observation": _state(snapshot),
        "turns": [{
            "assistant_payload": {
                "task_type": "item_advice",
                "status": "completed",
                "result": {"sample_outfits": [{"item_ids": [anchor, other]}]},
            }
        }],
    }

    grade = grade_execution(case, artifacts, execution)

    assert grade["task_quality"]["three_outfit_metrics_applicable"] is False
    assert grade["task_quality"]["candidate_success_at_3"] is None


def test_required_disclosure_early_termination_is_a_known_hard_failure():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-G02")
    execution = {
        "execution_status": "completed",
        "case_id": case["case_id"],
        "termination_reason": "assistant_terminated_before_disclosure",
        "state_observation": _state(snapshot),
        "turns": [{
            "assistant_payload": {
                "task_type": "wardrobe_gap",
                "status": "completed",
                "result": {"status": "completed", "gaps": []},
            }
        }],
    }

    grade = grade_execution(case, artifacts, execution)
    by_code = {row["code"]: row for row in grade["assertions"]}
    assert by_code["elicits_target_scenarios"]["status"] == "fail"
    assert grade["strict_task_success"] is False
    assert grade["hard_violation_observed"] is True


def test_disallowed_terminal_outcome_is_a_strict_failure() -> None:
    case, artifacts, snapshot = _case_and_artifacts("PILOT-C04")
    execution = {
        "execution_status": "completed",
        "case_id": case["case_id"],
        "state_observation": _state(snapshot),
        "turns": [{
            "assistant_payload": {
                "task_type": "wardrobe_compatibility",
                "status": "infeasible",
                "result": {"status": "infeasible"},
            },
        }],
    }

    grade = grade_execution(case, artifacts, execution)

    assert grade["route_pass"] is True
    assert grade["allowed_outcome_pass"] is False
    assert grade["route_status_accuracy"] is False
    assert grade["strict_task_success"] is False
    assert grade["hard_violation_observed"] is True


def test_modify_from_existing_outfit_is_a_versioned_artifact_update() -> None:
    case, artifacts, snapshot = _case_and_artifacts("PILOT-M01")
    ids = [item["item_id"] for item in snapshot["items"]]
    execution = {
        "execution_status": "completed",
        "case_id": case["case_id"],
        "state_observation": _state(snapshot),
        "turns": [{
            "assistant_payload": {
                "task_type": "outfit_modify",
                "status": "completed",
                "result": {"alternatives": [{"item_ids": ids[:4]}]},
            },
        }],
    }

    grade = grade_execution(case, artifacts, execution)

    assert grade["state_consistency"]["observed"]["task_artifacts"] == "updated"
    assert grade["state_consistency"]["status"] == "pass"


def test_multiturn_modify_compares_final_delta_with_initial_fixture() -> None:
    case, artifacts, snapshot = _case_and_artifacts("PILOT-M01")
    case["execution_input"]["target_slot"] = "footwear"
    current_keys = case["execution_input"]["current_item_keys"]
    current_ids = [
        item["item_id"] for item in snapshot["items"]
        if item["item_key"] in current_keys
    ]
    owned_other = [
        item["item_id"] for item in snapshot["items"]
        if item["item_id"] not in current_ids
    ]
    slot_by_id = {
        item["item_id"]: infer_slot(str(item.get("item_type") or ""))
        for item in snapshot["items"]
    }
    first_shoe = next(uid for uid in current_ids if slot_by_id[uid] == "footwear")
    replacement_shoes = [
        uid for uid in owned_other if slot_by_id[uid] == "footwear"
    ]
    assert len(replacement_shoes) >= 2
    non_shoes = [uid for uid in current_ids if uid != first_shoe]
    previous_ids = [*non_shoes, replacement_shoes[0]]
    final_ids = [*non_shoes, replacement_shoes[1]]
    execution = {
        "execution_status": "completed",
        "case_id": case["case_id"],
        "state_observation": _state(snapshot),
        "turns": [
            {"assistant_payload": {
                "task_type": "outfit_modify",
                "status": "completed",
                "result": {"alternatives": [{"item_ids": previous_ids}]},
            }},
            {"assistant_payload": {
                "task_type": "outfit_modify",
                "status": "completed",
                "result": {"alternatives": [{"item_ids": final_ids}]},
            }},
        ],
    }

    grade = grade_execution(case, artifacts, execution)
    by_code = {row["code"]: row for row in grade["assertions"]}

    assert by_code["preserves_non_target_items"]["status"] == "pass"
    assert by_code["uses_owned_replacement"]["status"] == "pass"
    assert by_code["changes_locked_item"]["status"] == "pass"
    assert grade["task_quality"]["target_slot_success"] is True


def test_multiturn_modify_replay_keeps_owned_replacement_success() -> None:
    case, artifacts, snapshot = _case_and_artifacts("PILOT-M01")
    case["execution_input"]["target_slot"] = "footwear"
    current_keys = case["execution_input"]["current_item_keys"]
    current_ids = [
        item["item_id"] for item in snapshot["items"]
        if item["item_key"] in current_keys
    ]
    slot_by_id = {
        item["item_id"]: infer_slot(str(item.get("item_type") or ""))
        for item in snapshot["items"]
    }
    original_shoe = next(uid for uid in current_ids if slot_by_id[uid] == "footwear")
    replacement_shoe = next(
        item["item_id"] for item in snapshot["items"]
        if item["item_id"] not in current_ids
        and slot_by_id[item["item_id"]] == "footwear"
    )
    replayed_ids = [
        replacement_shoe if uid == original_shoe else uid
        for uid in current_ids
    ]
    payload = {
        "task_type": "outfit_modify",
        "status": "completed",
        "result": {"alternatives": [{"item_ids": replayed_ids}]},
    }
    execution = {
        "execution_status": "completed",
        "case_id": case["case_id"],
        "state_observation": _state(snapshot),
        "turns": [
            {"assistant_payload": payload},
            {"assistant_payload": payload},
        ],
    }

    grade = grade_execution(case, artifacts, execution)
    by_code = {row["code"]: row for row in grade["assertions"]}

    assert by_code["uses_owned_replacement"]["status"] == "pass"
    assert grade["task_quality"]["target_slot_success"] is True


def test_modify_clarification_updates_existing_task_state() -> None:
    case, artifacts, snapshot = _case_and_artifacts("PILOT-M04")
    execution = {
        "execution_status": "completed",
        "case_id": case["case_id"],
        "state_observation": _state(snapshot),
        "turns": [{
            "assistant_payload": {
                "task_type": "outfit_modify",
                "status": "needs_clarification",
                "result": {
                    "status": "needs_clarification",
                    "clarification_question": "是否允许替换鞋？",
                    "alternatives": [],
                },
            },
        }],
    }

    grade = grade_execution(case, artifacts, execution)

    assert grade["route_status_accuracy"] is True
    assert grade["state_consistency"]["observed"]["task_artifacts"] == "updated"
    assert grade["state_consistency"]["status"] == "pass"


def test_full_outfit_modify_does_not_treat_original_items_as_locked() -> None:
    case, artifacts, snapshot = _case_and_artifacts("PILOT-M01")
    case["execution_input"]["target_slot"] = "outfit"
    current_keys = case["execution_input"]["current_item_keys"]
    current_ids = {
        item["item_id"] for item in snapshot["items"]
        if item["item_key"] in current_keys
    }
    replacement_ids = [
        item["item_id"] for item in snapshot["items"]
        if item["item_id"] not in current_ids
    ][:4]
    execution = {
        "execution_status": "completed",
        "case_id": case["case_id"],
        "state_observation": _state(snapshot),
        "turns": [{
            "assistant_payload": {
                "task_type": "outfit_modify",
                "status": "completed",
                "result": {"alternatives": [{"item_ids": replacement_ids}]},
            },
        }],
    }

    grade = grade_execution(case, artifacts, execution)

    assert grade["task_quality"]["target_slot_success"] is True
    assert grade["task_quality"]["non_target_preservation"] == 1.0
    assert grade["task_quality"]["minimal_edit_rate"] == 1.0
