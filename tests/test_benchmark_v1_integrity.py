import json
from pathlib import Path

import pytest

from evals.benchmark_v1.pilot.grade_report import grade_report
from evals.benchmark_v1.pilot.merge_execution_reports import merge_reports
from evals.benchmark_v1.pilot.blind_judge import build_blind_judge_input, _candidate_request
from tests.test_benchmark_v1_blind_judge import _case_and_artifacts, _recommend_execution


def test_reviewed_development_keeps_locked_and_original_cases_unchanged():
    from evals.benchmark_v1.formal_natural_v3.reviewed_development import reviewed_development

    base = Path(__file__).resolve().parents[1] / "evals/benchmark_v1/formal_natural_v3"
    source = json.loads((base / "natural_formal_manifest.json").read_text(encoding="utf8"))
    original = json.dumps(source)
    reviewed = reviewed_development(source)
    assert json.dumps(source) == original
    assert len(reviewed["cases"]) == 48
    assert all(case["split"] == "development" for case in reviewed["cases"])
    assert set(reviewed["oracle_changes"].values()) == {"explicit_target_exception", "reference_only"}
    assert reviewed["source_sha256"] == source["sha256"]
    assert reviewed["sha256"] != source["sha256"]


def test_reference_style_uses_declared_metrics_and_requires_complete_outfit():
    from evals.benchmark_v1.pilot.oracle_grader import grade_execution
    from evals.benchmark_v1.pilot.blind_judge import _merge_quality_metrics

    case, artifacts, snapshot = _case_and_artifacts("PILOT-R01")
    execution = _recommend_execution(case, snapshot)
    case["task_type"] = "style_advice"
    case["oracle"]["must"] = [dict(code="excludes_reference_item", grader="code")]
    quality = grade_execution(case, artifacts, execution)["task_quality"]
    assert quality["pending"] == ["style_fidelity"]
    merged = _merge_quality_metrics(quality, {"quality_dimensions": [{"name": "style_fidelity", "score": 3}]}, [])
    assert merged["pending"] == [] and merged["style_fidelity"] == 0.3
    execution["turns"][0]["assistant_payload"]["result"] = {"sample_outfits": []}
    assert grade_execution(case, artifacts, execution)["assertions"][0]["status"] == "fail"


def test_static_history_and_business_limit_survive_blinding():
    case, artifacts, snapshot = _case_and_artifacts("PILOT-R01")
    execution = _recommend_execution(case, snapshot)
    execution["prior_business_history"] = [
        {"role": "user", "content": "去西岸美术馆", "trace": "hidden"},
        {"role": "assistant", "content": "想穿得舒服点吗？"},
    ]
    execution["turns"][0]["assistant_payload"]["result"]["message"] = "可用近似方案；外套无法确认防风。"
    packet = build_blind_judge_input(case, artifacts, execution)
    assert "历史用户：去西岸美术馆" in _candidate_request(case, execution)
    assert packet["prior_business_history"][0] == {"role": "user", "content": "去西岸美术馆"}
    assert "无法确认防风" in packet["normalized_business_result"]["message"]
    assert "可用近似方案" not in packet["normalized_business_result"]["message"]


def test_error_is_counted_and_incomplete_plan_rejected(tmp_path):
    manifest = tmp_path / "m.json"
    artifacts = tmp_path / "a.json"
    manifest.write_text(json.dumps({"sha256": "m", "cases": [{"case_id": "A", "task_type": "item_advice"}]}))
    artifacts.write_text("{}")
    report = {"manifest_sha256": "m", "selected_case_ids": ["A"],
              "results": [{"case_id": "A", "execution_status": "error"}]}
    result = grade_report(report, manifest_path=manifest, artifacts_path=artifacts)
    assert result["aggregate"]["case_count"] == result["aggregate"]["known_strict_failure_count"] == 1
    assert not result["full_oracle_grading_complete"]
    assert result["aggregate"]["strict_task_success_rate"] is None
    report["selected_case_ids"].append("B")
    with pytest.raises(ValueError, match="selection"):
        grade_report(report, manifest_path=manifest, artifacts_path=artifacts)


@pytest.mark.parametrize("reason, expected", [("completed", True), ("unanswered_field:city", None)])
def test_recovery_preserves_intermediate_failures(tmp_path, monkeypatch, reason, expected):
    manifest = tmp_path / "m.json"
    artifacts = tmp_path / "a.json"
    manifest.write_text(json.dumps({"sha256": "m", "cases": [{"case_id": "A", "task_type": "item_advice"}]}))
    artifacts.write_text("{}")
    monkeypatch.setattr("evals.benchmark_v1.pilot.grade_report.grade_execution", lambda *_: {
        "case_id": "A", "task_type": "item_advice", "fully_graded": True, "strict_task_success": True,
    })
    report = {"manifest_sha256": "m", "selected_case_ids": ["A"], "results": [{
        "case_id": "A", "execution_status": "completed", "termination_reason": reason,
        "turns": [{"assistant_payload": {"status": status}} for status in ("failed", "completed")],
    }]}
    result = grade_report(report, manifest_path=manifest, artifacts_path=artifacts)
    assert result["aggregate"]["cases_with_intermediate_failures"] == 1
    assert result["aggregate"]["incomplete_simulations"] == int(expected is None)
    assert result["grades"][0]["strict_task_success"] is expected
    assert result["full_oracle_grading_complete"] == (expected is True)


def test_visual_evidence_shared_without_overwriting_catalog():
    from evals.benchmark_v1.pilot.blind_judge import _judge_items, _item_text
    closet = [{"item_id": "x", "source": "polyvore", "color": "unknown"}]
    execution = {"visual_items_seeded": 1, "visual_evidence": {"x": {"colors": ["gray"]}}}
    item = _judge_items(closet, execution)[0]
    assert item["color"] == "unknown" and item["visual_inference"]["colors"] == ["gray"]
    assert "gray" in _item_text(item)
    with pytest.raises(ValueError):
        _judge_items(closet, {"visual_items_seeded": 1})


def test_visible_properties_reach_judge_without_metadata_or_catalog_overwrite():
    from evals.benchmark_v1.pilot.blind_judge import _judge_items, _item_text
    from evals.benchmark_v1.pilot.run_pilot import visual_evidence
    from styleforge.services.catalog_attributes import VISIBLE_FIELDS

    closet = [{"item_id": "d", "dataset_item_id": "1", "source": "polyvore", "color": "black"}]
    attrs = {"fit": "relaxed", "silhouette": "straight", "neckline": "v-neck", "collar": "none",
             "pattern": "floral", "length": "midi", "sleeve_length": "short", "primary_color": "tan",
             "provider": "private"}
    evidence = visual_evidence({"environment": {"closet_snapshot_id": "s"}},
        {"closet_snapshots": [{"snapshot_id": "s", "items": closet}]}, {"1": {"attributes": attrs}})
    item = _judge_items(closet, {"visual_items_seeded": 1, "visual_evidence": evidence})[0]
    assert all(item["visual_inference"][k] == attrs[k] for k in VISIBLE_FIELDS)
    assert item["color"] == "black" and item["visual_inference"]["primary_color"] == "tan"
    assert "private" not in _item_text(item) and "v-neck" in _item_text(item)


def test_no_merging_cache_variants():
    def report(key):
        return {"schema_version": "styleforge.benchmark-v1.pilot-execution.v1",
                "manifest_sha256": "m", "preflight": {"vision_cache_sha256": key},
                "results": [{"case_id": key, "execution_status": "completed"}]}
    with pytest.raises(ValueError, match="vision_cache"):
        merge_reports([report("A"), report("B")])
    newer = report("A")
    newer["preflight"]["visual_evidence_version"] = "visible_fields_v2"
    with pytest.raises(ValueError, match="visual_evidence_version"):
        merge_reports([report("A"), newer])
