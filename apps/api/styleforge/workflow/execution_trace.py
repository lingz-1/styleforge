"""Summarize observed outcomes without treating a planned route as execution."""

from typing import Any


def execution_trace(outcomes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for number, result in enumerate(outcomes, 1):
        if not isinstance(result, dict):
            continue

        def record(node: str, status: str) -> None:
            rows.append({"node": node, "status": status, "group": number})

        if result.get("master_plan"):
            record("master_plan", "recorded")
        if result.get("research_evidence"):
            record("research_evidence", "recorded")
        handoff = result.get("handoff_result")
        status = handoff.get("status") if isinstance(handoff, dict) else getattr(handoff, "status", None)
        if status:
            record("handoff", str(status).lower())
        if result.get("status"):
            record("outcome", str(result["status"]))
    return rows
