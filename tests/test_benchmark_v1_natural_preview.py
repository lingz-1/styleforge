from __future__ import annotations

from evals.benchmark_v1.formal_natural_v2.audit_preview import audit


def test_natural_preview_distribution_and_visible_language() -> None:
    report = audit()

    assert report["status"] == "pass"
    assert report["case_count"] == 36
    assert report["task_distribution_pass"] is True
    assert report["interaction_distribution_pass"] is True
    assert report["unique_initial_message_count"] == 36
    assert report["visible_meta_language_violation_count"] == 0
    assert report["interaction_contract_issue_count"] == 0
    assert report["human_tone_review_required"] is True
    assert report["full_240_generation_allowed"] is False
