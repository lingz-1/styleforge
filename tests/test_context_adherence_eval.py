"""Contract tests for the deterministic context-adherence A/B benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.runners.evaluate_context_adherence import (
    evaluate_context_adherence,
    load_cases,
)
from evals.quality_benchmark import load_quality_cases


CASES_PATH = Path("evals/cases/context_adherence.json")
SYSTEM_CASES_PATH = Path("evals/cases/context_system_smoke_v1.json")


def test_context_adherence_cases_are_balanced_across_failure_modes() -> None:
    cases = load_cases(CASES_PATH)
    counts = {
        category: sum(case["category"] == category for case in cases)
        for category in {case["category"] for case in cases}
    }

    assert len(cases) == 36
    assert counts == {
        "contextual_scope": 10,
        "thread_override": 6,
        "cross_layer_dedup": 4,
        "irrelevant_filter": 4,
        "thread_profile_precedence": 4,
        "role_visibility": 4,
        "route_plan_separation": 4,
    }


def test_current_context_pipeline_beats_frozen_legacy_contract() -> None:
    report = evaluate_context_adherence(CASES_PATH)
    legacy = report["variants"]["legacy"]
    current = report["variants"]["current"]

    assert current["metrics"]["exact_match_rate"] == 1.0
    assert current["metrics"]["context_leakage_rate"] == 0.0
    assert current["metrics"]["duplicate_memory_rate"] == 0.0
    assert current["metrics"]["over_injection_rate"] == 0.0
    assert legacy["metrics"]["exact_match_rate"] < current["metrics"]["exact_match_rate"]
    assert legacy["metrics"]["context_leakage_rate"] > current["metrics"]["context_leakage_rate"]
    assert legacy["metrics"]["duplicate_memory_rate"] > current["metrics"]["duplicate_memory_rate"]
    assert report["comparison"]["improved_case_count"] > 0
    assert report["comparison"]["regressed_case_count"] == 0


def test_case_loader_rejects_duplicate_ids(tmp_path: Path) -> None:
    payload = {
        "schema_version": "styleforge.context-adherence.v1",
        "cases": [
            {
                "id": "duplicate",
                "category": "contextual_scope",
                "operation": "retrieve",
                "expected_tokens": [],
            },
            {
                "id": "duplicate",
                "category": "thread_override",
                "operation": "thread_update",
                "expected_tokens": [],
            },
        ],
    }
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate id"):
        load_cases(path)


def test_context_system_smoke_has_twelve_configured_cases() -> None:
    cases = load_quality_cases(SYSTEM_CASES_PATH)

    assert len(cases) == 12
    assert all(case.execution_modes == ("configured",) for case in cases)
    assert all(case.evaluation_group == "robustness" for case in cases)
    assert {case.split for case in cases} == {"validation", "holdout"}
