from evals.benchmark_v1._canonical import content_sha256
from evals.benchmark_v1.pilot.merge_execution_reports import merge_reports
from evals.benchmark_v1.pilot.run_pilot import _tool_execution_metrics


def _report(results, suffix):
    payload = {
        "schema_version": "styleforge.benchmark-v1.pilot-execution.v1",
        "manifest_sha256": "manifest",
        "preflight": {"runtime": suffix},
        "results": results,
    }
    payload["sha256"] = content_sha256(payload)
    return payload


def test_later_report_replaces_case_and_recomputes_counts():
    first = _report([
        {"case_id": "A", "execution_status": "completed", "route_pass": True,
         "allowed_outcome_pass": True, "value": "old"},
        {"case_id": "B", "execution_status": "completed", "route_pass": True,
         "allowed_outcome_pass": False},
    ], "first")
    second = _report([
        {"case_id": "B", "execution_status": "completed", "route_pass": True,
         "allowed_outcome_pass": True, "value": "new"},
    ], "second")

    merged = merge_reports([first, second])

    assert [row["case_id"] for row in merged["results"]] == ["A", "B"]
    assert merged["results"][1]["value"] == "new"
    assert merged["route_pass_count"] == 2
    assert merged["allowed_outcome_pass_count"] == 2
    assert merged["preflight"]["runtime"] == "second"


def test_tool_metrics_separate_recovered_and_unrecovered_failures():
    turns = [{"assistant_payload": {"diagnostics": {"agent_tools": {"trace": [
        {"tool": "modify_outfit", "status": "error"},
        {"tool": "modify_outfit", "status": "ok"},
        {"tool": "search_wardrobe", "status": "error"},
    ]}}}}]

    metrics = _tool_execution_metrics(turns)

    assert metrics == {
        "failed_tool_calls": 2,
        "recovered_tool_calls": 1,
        "unrecovered_tool_failures": 1,
        "tool_error_free": False,
        "tool_execution_success": False,
        "tool_recovery_success": None,
    }


def test_tool_metrics_accept_explicit_workflow_fallback_recovery():
    turns = [{"assistant_payload": {
        "diagnostics": {"agent_tools": {"trace": [
            {"tool": "modify_outfit", "status": "error"},
        ]}},
        "agentic_outcome": {"batch_tool_failures_recovered": True},
    }}]

    metrics = _tool_execution_metrics(turns)

    assert metrics == {
        "failed_tool_calls": 1,
        "recovered_tool_calls": 1,
        "unrecovered_tool_failures": 0,
        "tool_error_free": False,
        "tool_execution_success": True,
        "tool_recovery_success": True,
    }
