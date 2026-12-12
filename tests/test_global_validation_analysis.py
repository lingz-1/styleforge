from copy import deepcopy

import pytest

from evals.analysis.global_validation import compare, outfit_scores, rate, summarize


def _case(route="outfit_recommend"):
    return {"id": "c", "expected_route": route, "expected_status": "completed",
            "difficulty": "standard", "fixture": "wardrobe", "quality_track": "primary"}


def _row(route="outfit_recommend"):
    return {"id": "c", "expected_route": route, "actual_route": route,
            "expected_status": "completed", "actual_status": "completed",
            "passed": True, "contract_pass": True, "quality_eligible": True,
            "quality_pass": True, "duration_ms": 1234, "issue_categories": [],
            "outfit_judges": [{"rank": i, "profile": "outfit", "overall": 80} for i in range(1, 4)],
            "outfit_quality": {"outfit_count": 3, "hard_valid_at_3": [True, True, True]},
            "independent_judge": {"profile": "outfit", "overall": 80}}


def test_missing_top1_is_not_replaced_by_rank2():
    row = _row()
    row["outfit_judges"][0] = {"rank": 1, "error": "judge failed"}
    assert 1 not in outfit_scores(row)
    result = summarize([row], {"c": _case()})
    assert result["outfit_quality"]["top1"]["mean"] is None
    assert result["outfit_quality"]["top1_quality_hard_pass_including_missing"]["rate"] == 0
    assert result["outfit_quality"]["individual_quality_hard_pass_at_planned_3"]["rate"] == .666667


def test_missing_quality_keeps_full_denominator():
    row = _row()
    row.update(quality_pass=None, independent_judge={}, outfit_judges=[])
    result = summarize([row], {"c": _case()})
    assert result["quality_pass_including_missing"]["denominator"] == 1
    assert result["quality_pass_including_missing"]["rate"] == 0
    assert result["outfit_quality"]["top1"]["mean"] is None


def test_task_scores_are_not_outfit_quality_or_zero_placeholders():
    row = _row("outfit_modify")
    row.update(outfit_judges=[], independent_judge={"profile": "task", "overall": 88})
    result = summarize([row], {"c": _case("outfit_modify")})
    assert result["outfit_quality"]["top1"]["count"] == 0
    assert result["task_answer_scores_not_outfit_quality"]["mean"] == 88


def test_hard_violation_does_not_pass_by_high_outfit_score():
    row = _row()
    row["outfit_quality"]["hard_valid_at_3"] = [False, False, False]
    result = summarize([row], {"c": _case()})
    assert result["outfit_quality"]["top1"]["mean"] == 80
    assert result["outfit_quality"]["all3_quality_hard_pass_including_missing"]["rate"] == 0


def test_case_latency_keeps_failures_and_success_latency_is_labeled():
    row = _row()
    row.update(actual_status="execution_error", contract_pass=False, duration_ms=10000)
    result = summarize([row], {"c": _case()})
    assert result["generation_ms_all_including_failures_and_preturns"]["p95"] == 10000
    assert result["generation_ms_standard_singleturn_contract_success"]["count"] == 0


def test_empty_denominator_is_unknown_not_zero_success():
    assert rate(0, 0)["rate"] is None
    assert rate(1, 1)["wilson95"][0] < 1


def test_pair_requires_full_cases_and_matching_fact_protocol():
    left = {"variant": "B3", "results": [_row()], "vision_attributes": {"sha256": "same"}}
    right = {"variant": "B2", "results": [_row()], "vision_attributes": {"sha256": "same"}}
    result = compare(left, right, {"c": _case()})
    assert result["paired_top1_delta_complete_pairs_only"]["mean"] == 0
    broken = deepcopy(right)
    broken["results"] = []
    with pytest.raises(ValueError, match="exactly once"):
        compare(left, broken, {"c": _case()})
    broken = deepcopy(right)
    broken["vision_attributes"]["sha256"] = "different"
    with pytest.raises(ValueError, match="fact protocol"):
        compare(left, broken, {"c": _case()})


def test_pair_rejects_reused_judge_cache():
    left = {"variant": "B3", "results": [_row()]}
    right = {"variant": "B2", "results": [_row()], "judge_cache": {"enabled": True}}
    with pytest.raises(ValueError, match="forbids"):
        compare(left, right, {"c": _case()})
