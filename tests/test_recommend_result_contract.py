from styleforge.services.recommend_result_contract import (
    OUTFIT_RECOMMEND_RESULT_SCHEMA,
    normalize_outfit_recommend_result,
)


def test_normalizes_deterministic_flat_result() -> None:
    recommendations = [{"outfit_id": "local-1", "item_ids": ["top", "pants"]}]

    normalized = normalize_outfit_recommend_result(
        {
            "run_id": "engine-run",
            "status": "completed",
            "recommendations": recommendations,
            "diagnostics": {"generated_candidate_count": 1},
        },
        run_id="task-run",
    )

    assert normalized["schema_version"] == OUTFIT_RECOMMEND_RESULT_SCHEMA
    assert normalized["run_id"] == "task-run"
    assert normalized["status"] == "completed"
    assert normalized["structured_result"] == {
        "run_id": "task-run",
        "status": "completed",
        "recommendations": recommendations,
        "satisfaction_status": "fully_satisfied",
        "delivery_status": "strict",
        "target_outfit_count": 1,
        "available_outfit_count": 1,
        "usable_outfit_count": 1,
        "returned_outfit_count": 1,
        "unmet_constraints": [],
        "coverage_limit_reason": "",
    }
    assert normalized["recommendations"] == recommendations
    assert normalized["diagnostics"] == {"generated_candidate_count": 1}


def test_normalizes_agentic_structured_result_and_replaces_divergent_alias() -> None:
    canonical = [{"outfit_id": "agentic-1", "item_ids": ["top", "skirt"]}]

    normalized = normalize_outfit_recommend_result(
        {
            "status": "completed",
            "structured_result": {
                "run_id": "",
                "status": "completed",
                "recommendations": canonical,
            },
            "recommendations": [{"outfit_id": "stale"}],
        },
        run_id="task-run",
    )

    assert normalized["structured_result"]["recommendations"] == canonical
    assert normalized["recommendations"] == canonical
    assert normalized["structured_result"]["run_id"] == "task-run"
    assert normalized["structured_result"]["satisfaction_status"] == "fully_satisfied"


def test_normalizes_missing_recommendations_for_terminal_result() -> None:
    normalized = normalize_outfit_recommend_result(
        {"message": "需要补充场合"},
        run_id="task-run",
        status="needs_clarification",
    )

    assert normalized["status"] == "needs_clarification"
    assert normalized["structured_result"]["status"] == "needs_clarification"
    assert normalized["structured_result"]["recommendations"] == []
    assert normalized["structured_result"]["satisfaction_status"] == "unknown"
    assert normalized["structured_result"]["available_outfit_count"] == 0
    assert normalized["recommendations"] == []


def test_normalizes_partial_legacy_result_against_requested_target() -> None:
    normalized = normalize_outfit_recommend_result(
        {
            "status": "completed",
            "recommendations": [
                {"outfit_id": "only-1", "item_ids": ["top", "bottom", "shoe"]}
            ],
        },
        run_id="task-run",
        target_outfit_count=3,
    )

    structured = normalized["structured_result"]
    assert structured["satisfaction_status"] == "partially_satisfied"
    assert structured["target_outfit_count"] == 3
    assert structured["available_outfit_count"] == 1
    assert structured["returned_outfit_count"] == 1
    assert "仅找到 1 套可交付方案" in structured["coverage_limit_reason"]
    assert "未使用重复或未通过约束校验的候选凑数" in structured[
        "coverage_limit_reason"
    ]


def test_normalizes_explicit_degraded_delivery_without_calling_it_strict() -> None:
    recommendation = {
        "outfit_id": "approx-1",
        "item_ids": ["top", "bottom", "shoe"],
        "hard_valid": True,
        "acceptance_status": "DEGRADED_ACCEPTED",
        "delivery_tier": "degraded_usable",
    }
    normalized = normalize_outfit_recommend_result(
        {"status": "completed", "recommendations": [recommendation]},
        run_id="task-run",
        target_outfit_count=1,
    )

    structured = normalized["structured_result"]
    assert structured["delivery_status"] == "degraded_usable"
    assert structured["satisfaction_status"] == "partially_satisfied"
    assert structured["available_outfit_count"] == 0
    assert structured["usable_outfit_count"] == 1
