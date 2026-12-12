from evals.benchmark_v1.analyze_data_attribution import analyze


def test_data_attribution_separates_direct_limits_from_risk() -> None:
    case = {
        "case_id": "C1",
        "task_type": "outfit_recommend",
        "environment": {"closet_snapshot_id": "closet-1"},
        "output_contract": {
            "required_candidate_count": 3,
            "three_outfit_metrics_applicable": True,
        },
        "oracle": {
            "allowed_outcomes": ["completed"],
            "must": [],
            "must_not": [{"code": "claims_unsupported_item_fact"}],
        },
    }
    artifacts = {
        "closet_snapshots": [{
            "snapshot_id": "closet-1",
            "fixture_name": "sparse",
            "items": [{
                "item_key": "top-1", "item_type": "shirt", "color": "blue",
                "source": "polyvore", "description": "", "features": [],
                "relative_image_path": "top.jpg",
            }],
        }],
    }
    grades = {
        "sha256": "grade-sha",
        "grades": [{
            "case_id": "C1",
            "strict_task_success": False,
            "route_status_accuracy": True,
            "assertions": [],
            "state_consistency": {"status": "pass"},
            "reasonable_output": {"status": "pass"},
            "task_quality": {"strict_quality_gate_pass": False},
            "tool_execution_success": True,
        }],
    }

    report = analyze({"sha256": "manifest-sha", "cases": [case]}, artifacts, grades)
    row = report["results"][0]

    assert row["direct_data_limitation"] is True
    assert row["requires_evidence_honesty"] is True
    assert "structural_candidate_capacity" in row["data_risk_flags"]
    assert row["attribution"] == "direct_data_limitation_with_system_failure"
    assert report["summary"]["direct_data_limitation_count"] == 1
