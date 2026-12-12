from __future__ import annotations

from evals.benchmark_v1.formal.audit_formal import audit


def test_formal_audit_has_no_programmatic_blocking_errors() -> None:
    report = audit()

    assert report["error_count"] == 0
    assert report["status"] == "program_validated_with_human_gates"
    assert report["formal_locked_test_ready"] is False
    warning_names = {row["name"] for row in report["human_gate_warnings"]}
    assert warning_names == {
        "calibration_outputs_pending",
        "high_similarity_manual_review",
        "human_case_review",
    }
