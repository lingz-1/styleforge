from copy import deepcopy
import json

import pytest

from evals.analysis.acceptance_profiles import analyze_report, main


def _row():
    return {"id": "example", "expected_route": "outfit_recommend", "actual_route": "outfit_recommend",
            "expected_status": "completed", "actual_status": "completed", "quality_eligible": True,
            "contract_pass": True, "passed": False, "duration_ms": 6000, "llm_call_count": 3,
            "issue_categories": ["independent_judge_below_minimum"],
            "independent_judge": {"profile": "outfit", "overall": 66},
            "outfit_judges": [{"profile": "outfit", "rank": i, "overall": score}
                              for i, score in enumerate([66, 72, 64], 1)],
            "outfit_quality": {"hard_valid_at_3": [True, True, True], "outfit_count": 3}}


def _report(row=None):
    return {"contract_protocol": "per_outfit_v2", "case_count": 1, "variant": "B3", "results": [row or _row()]}


def test_profiles_lower_only_numeric_acceptance_and_never_rewrite_scores():
    source = _report()
    frozen = deepcopy(source)
    result = analyze_report(source)
    assert source == frozen
    basic, good = result["profiles"].values()
    assert basic["retrospective_case_acceptance_not_outfit_quality"]["rate"] == 1
    assert good["retrospective_case_acceptance_not_outfit_quality"]["rate"] == 0
    assert basic["outfit_quality"]["individual_pass_at_planned_3"]["rate"] == .666667
    assert good["outfit_quality"]["individual_pass_at_planned_3"]["rate"] == .333333
    assert result["unchanged_quality_scores"]["top1"]["mean"] == 66
    assert result["generation_efficiency"]["within_5s_among_completed"]["rate"] == 0


@pytest.mark.parametrize("issue", ["foreign_item", "anchor_item_missing", "status_mismatch", "required_slot_missing"])
def test_high_score_cannot_relax_any_non_quality_issue(issue):
    row = _row()
    row.update(independent_judge={"overall": 100}, issue_categories=[issue])
    assert analyze_report(_report(row))["profiles"]["basic_usefulness_65"][
        "retrospective_case_acceptance_not_outfit_quality"]["rate"] == 0


def test_missing_top1_is_not_replaced_by_rank2_and_missing_results_are_not_dropped():
    row = _row()
    row.update(actual_status="execution_error", contract_pass=False, independent_judge={},
               outfit_judges=[{"profile": "outfit", "rank": 2, "overall": 90}], duration_ms=1000)
    result = analyze_report(_report(row))
    assert result["unchanged_quality_scores"]["top1"]["mean"] is None
    assert result["profiles"]["basic_usefulness_65"]["outfit_quality"][
        "individual_pass_at_planned_3"]["denominator"] == 3
    assert result["profiles"]["basic_usefulness_65"]["outfit_quality"][
        "individual_pass_at_planned_3"]["rate"] == 0
    assert result["generation_efficiency"]["within_5s_among_all_requests"]["rate"] == 0


def test_task_answer_score_is_not_used_as_item_advice_outfit_quality():
    row = _row()
    row.update(expected_route="item_advice", actual_route="item_advice", issue_categories=[],
               independent_judge={"profile": "task", "overall": 88})
    row["outfit_quality"]["hard_valid_at_3"] = [False, True, True]
    result = analyze_report(_report(row))
    assert result["unchanged_quality_scores"]["top1"]["mean"] == 66
    basic = result["profiles"]["basic_usefulness_65"]["outfit_quality"]
    assert basic["top1_pass_including_missing"]["rate"] == 0
    assert basic["all_3_pass_including_missing"]["rate"] == 0


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, "90"])
def test_invalid_judge_score_is_not_a_success(value):
    row = _row()
    row["independent_judge"]["overall"] = value
    assert analyze_report(_report(row))["profiles"]["basic_usefulness_65"][
        "retrospective_case_acceptance_not_outfit_quality"]["rate"] == 0


def test_old_contract_or_duplicate_cases_cannot_silently_enter_new_profile():
    report = _report()
    report["contract_protocol"] = "legacy"
    with pytest.raises(ValueError, match="per_outfit_v2"):
        analyze_report(report)
    report = _report()
    report.update(results=[_row(), _row()], case_count=2)
    with pytest.raises(ValueError, match="exactly once"):
        analyze_report(report)


def test_cli_writes_separate_derived_report_and_refuses_to_overwrite(tmp_path, monkeypatch):
    from evals.analysis import acceptance_profiles as profiles

    source, target = tmp_path / "source.json", tmp_path / "derived.json"
    source.write_text(json.dumps(_report()), encoding="utf-8")
    frozen = source.read_bytes()
    monkeypatch.setattr(profiles, "ROOT", tmp_path)
    monkeypatch.setattr(profiles.argparse._sys, "argv", ["profile", "--source", str(source), "--report", str(target)])
    assert main() == 0
    assert source.read_bytes() == frozen
    assert json.loads(target.read_text())["source_unchanged_during_analysis"] is True
    with pytest.raises(ValueError, match="new workspace report"):
        main()
