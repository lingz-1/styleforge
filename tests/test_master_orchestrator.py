from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from styleforge.agentic.agentic_contract import AgentHandoffResult, ClarificationRequest
from styleforge.agentic.master_orchestrator import (
    BoundedMasterOrchestrator,
    compile_master_plan,
)


class _Graph:
    def __init__(self, name: str, events: list[str], result: dict[str, Any]) -> None:
        self.name = name
        self.events = events
        self.result = result

    def invoke(self, state: dict[str, Any]) -> dict[str, Any]:
        self.events.append(self.name)
        return {**state, **self.result}


class _Batch:
    def __init__(self, events: list[str], result: dict[str, Any] | None) -> None:
        self.events = events
        self.result = result

    def invoke(self, state: dict[str, Any], *, target_candidates: int):
        self.events.append(f"batch:{target_candidates}")
        if self.result is None:
            return None
        return {**state, **self.result}


def _orchestrator(
    events: list[str],
    *,
    research_result: dict[str, Any] | None = None,
    batch_result: dict[str, Any] | None = None,
) -> BoundedMasterOrchestrator:
    return BoundedMasterOrchestrator(
        direct_styling=_Graph("stylist", events, {"status": "done"}),
        batch_recommendation=_Batch(
            events,
            {"status": "done", "candidates": [{"item_ids": ["a", "b"]}]}
            if batch_result is None
            else batch_result,
        ),
        research=_Graph(
            "research",
            events,
            research_result
            or {"handoff_result": AgentHandoffResult(status="COMPLETED")},
        ),
        extension=_Graph(
            "extension",
            events,
            {"extension_result": {"status": "completed"}},
        ),
        evidence_store=SimpleNamespace(save=lambda *_args: events.append("evidence")),
    )


def test_plan_uses_batch_agents_for_ordinary_three_look_request() -> None:
    plan = compile_master_plan(
        task_type="outfit_recommend",
        target_candidates=3,
    )

    assert plan.mode == "batch_recommendation"
    assert plan.agents == ("stylist_batch", "critic_batch")
    assert plan.max_model_calls == 5
    assert plan.max_revision_rounds == 1
    assert plan.max_elapsed_seconds == 30.0
    assert plan.max_single_model_call_seconds == 15.0


def test_external_context_inserts_research_before_shared_batch() -> None:
    events: list[str] = []
    plan = compile_master_plan(
        task_type="outfit_recommend",
        target_candidates=3,
        needs_external_research=True,
    )
    outcome = _orchestrator(events).invoke({"run_id": "r-1"}, plan)

    assert plan.mode == "research_then_batch"
    assert plan.max_elapsed_seconds == 45.0
    assert events == ["research", "batch:3"]
    assert outcome["status"] == "done"
    assert outcome["master_plan"]["planner_source"] == "llm_semantic_route"


def test_single_look_with_external_context_researches_before_styling() -> None:
    events: list[str] = []
    plan = compile_master_plan(
        task_type="outfit_recommend",
        target_candidates=1,
        needs_external_research=True,
    )
    outcome = _orchestrator(events).invoke({}, plan)

    assert plan.mode == "research_then_styling"
    assert events == ["research", "stylist"]
    assert outcome["status"] == "done"


def test_research_clarification_stops_before_styling() -> None:
    events: list[str] = []
    plan = compile_master_plan(
        task_type="outfit_recommend",
        target_candidates=3,
        needs_external_research=True,
    )
    outcome = _orchestrator(
        events,
        research_result={
            "handoff_result": AgentHandoffResult(
                status="NEEDS_CLARIFICATION",
                clarification=ClarificationRequest(question="请确认目的地"),
            )
        },
    ).invoke({}, plan)

    assert events == ["research"]
    assert outcome["status"] == "needs_clarification"
    assert outcome["clarification_question"] == "请确认目的地"


def test_modify_uses_direct_stylist_critic_path() -> None:
    events: list[str] = []
    plan = compile_master_plan(task_type="outfit_modify")
    outcome = _orchestrator(events).invoke({}, plan)

    assert plan.agents == ("stylist", "critic")
    assert events == ["stylist"]
    assert outcome["status"] == "done"


def test_batch_failure_terminates_without_free_loop_fallback() -> None:
    events: list[str] = []
    orchestrator = BoundedMasterOrchestrator(
        direct_styling=_Graph("legacy-free-loop", events, {"status": "done"}),
        batch_recommendation=_Batch(events, None),
        research=_Graph("research", events, {}),
        extension=_Graph("extension", events, {}),
    )
    plan = compile_master_plan(
        task_type="outfit_recommend",
        target_candidates=3,
    )
    outcome = orchestrator.invoke({}, plan)

    assert events == ["batch:3"]
    assert outcome["status"] == "batch_failed"
    assert outcome["batch_failure_reason"] == "missing_batch_result"
    assert "infeasible_reason" not in outcome


def test_extension_task_uses_only_extension_agent() -> None:
    events: list[str] = []
    plan = compile_master_plan(task_type="wardrobe_gap")
    outcome = _orchestrator(events).invoke({}, plan)

    assert plan.mode == "extension"
    assert events == ["extension"]
    assert outcome["status"] == "completed"


def test_multi_look_item_advice_reserves_one_bounded_repair_round() -> None:
    plan = compile_master_plan(task_type="item_advice", target_candidates=3)

    assert plan.mode == "extension"
    assert plan.agents == ("extension",)
    assert plan.target_candidates == 3
    assert plan.max_revision_rounds == 1
    assert plan.max_model_calls == 7
    assert plan.max_elapsed_seconds == 45.0
    assert plan.reason == "multi_look_item_advice_with_bounded_revision"


def test_modify_timeout_honors_configuration_within_plan_limits():
    for configured, single, elapsed in [(5, 5, 30), (15, 15, 30), (22, 22, 44), (60, 30, 60)]:
        plan = compile_master_plan(task_type="outfit_modify", modify_call_timeout=configured)
        assert (plan.max_single_model_call_seconds, plan.max_elapsed_seconds) == (single, elapsed)
    stopped = compile_master_plan(task_type="outfit_modify", needs_clarification=True,
                                  modify_call_timeout=60)
    assert stopped.max_model_calls == stopped.max_elapsed_seconds == 0
