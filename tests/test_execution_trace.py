from types import SimpleNamespace

from styleforge.workflow.execution_trace import execution_trace


def test_trace_records_only_observed_results():
    assert execution_trace([{}, {"master_plan": {"agents": ["critic"]}, "status": "infeasible"}]) == [
        {"node": "master_plan", "status": "recorded", "group": 2},
        {"node": "outcome", "status": "infeasible", "group": 2},
    ]


def test_trace_keeps_handoff_separate_from_task_status():
    for handoff in (SimpleNamespace(status="COMPLETED"), {"status": "COMPLETED"}):
        rows = execution_trace([{
            "research_evidence": {"private": "hidden"},
            "handoff_result": handoff,
            "status": "needs_clarification",
        }])
        assert [row["status"] for row in rows] == ["recorded", "completed", "needs_clarification"]
        assert "hidden" not in str(rows)
