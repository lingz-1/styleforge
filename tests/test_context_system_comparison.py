"""Tests for repeated context-system A/B aggregation."""

from __future__ import annotations

import pytest

from evals.runners.summarize_context_system_before_after import summarize_before_after


def _report(policy: str, outcomes: list[bool]) -> dict:
    results = []
    for index, passed in enumerate(outcomes, 1):
        results.append(
            {
                "id": f"case-{index}",
                "passed": passed,
                "contract_pass": passed,
                "actual_route": "expected" if passed else "wrong",
                "expected_route": "expected",
                "actual_status": "completed" if passed else "failed",
                "expected_status": "completed",
                "duration_ms": 100.0 + index,
            }
        )
    return {
        "context_policy": policy,
        "results": results,
        "metrics": {
            "generation_llm": {"total_tokens": 1000},
            "agent_protocol": {"errors_total": 0},
            "independent_judge": {"mean_overall": 80.0, "evaluated_count": 2},
            "outfit_quality": {"top1_mean": 79.0, "top1_evaluated_count": 2},
        },
    }


def test_summarize_reports_uses_paired_observations() -> None:
    before = [_report("current", [True, False]), _report("current", [False, False])]
    current = [_report("current", [True, True]), _report("current", [False, True])]

    summary = summarize_before_after(before, current)

    assert summary["before"]["pass_rate"] == 0.25
    assert summary["after"]["pass_rate"] == 0.75
    assert summary["comparison"]["pass_rate_delta"] == 0.5
    assert summary["comparison"]["paired_observations"] == 4
    assert summary["comparison"]["improved"] == 2
    assert summary["comparison"]["regressed"] == 0
    assert summary["comparison"]["both_pass"] == 1
    assert summary["comparison"]["both_fail"] == 1


def test_summarize_reports_rejects_unpaired_runs() -> None:
    with pytest.raises(ValueError, match="same non-zero run count"):
        summarize_before_after([_report("current", [True])], [])


def test_summarize_before_after_counts_improvements_and_regressions() -> None:
    before = [_report("current", [False, True]), _report("current", [True, True])]
    after = [_report("current", [True, True]), _report("current", [False, True])]

    summary = summarize_before_after(before, after)

    assert summary["comparison"]["paired_observations"] == 4
    assert summary["comparison"]["improved"] == 1
    assert summary["comparison"]["regressed"] == 1
    assert summary["comparison"]["both_pass"] == 2
    assert summary["comparison"]["both_fail"] == 0
