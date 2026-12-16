from pathlib import Path

import pytest

from evals.runners.evaluate_wardrobe_quality import _execution_failure_payload, _sum_usage
from styleforge.agentic.batch_recommendation import BatchRecommendationRunner
from styleforge.agentic.outfit_review import BatchOutfitReviewer
from styleforge.agentic.context.assembler import ContextAssembler
from styleforge.agentic.context.prompt_assembler import PromptAssembler
from styleforge.agentic.environment import Draft
from styleforge.agentic.gates.environment import make_environment_gate
from styleforge.agentic.harness import StyleForgeHarness
from styleforge.core.categories import infer_slot
from styleforge.llm.client import LlmCallDiagnostics, LlmInvalidJson, LlmUnavailable
from styleforge.models.agent_tasks import Agent1TaskOutput
from styleforge.models.task import TaskExecutionInput
from styleforge.orchestration.semantic_constraints import semantic_constraint_issues, slot_choice_issues
from styleforge.orchestration.semantic_router import LlmTaskRouter
from styleforge.orchestration.task_router import TaskType
from styleforge.repositories.catalog_repository import upsert_items
from styleforge.repositories.database import database_session, initialize_database
from styleforge.repositories.task_run_repository import get_task_run
from styleforge.repositories.wardrobe_repository import add_items
from styleforge.tools.extension_items import item_summary
from styleforge.tools.extension_validation import _validate_item_advice
from styleforge.workflow.task_workflow import MultiTaskWorkflow
from tests.llm.fake_llm import FakeLlm
from tests.test_agentic_batch_recommendation import _reviews
from tests.test_semantic_slot_requirements import _environment, _state


CHOICE = {"source_text": "包或首饰至少一件", "slots": ["bag", "accessory"]}
INSTRUCTIONS = Path("apps/api/styleforge/agentic/instructions")


@pytest.mark.parametrize("present,missing", [(["bag"], False), (["accessory"], False),
                                           (["bag", "accessory"], False), (["footwear"], True)])
def test_choices_are_or_not_and(present, missing):
    assert bool(slot_choice_issues(present, [CHOICE])) is missing
    assert slot_choice_issues(present, []) == []


def test_multiple_choice_groups_all_need_evidence():
    choices = [CHOICE, {"source_text": "上衣或连衣裙", "slots": ["top", "one_piece"]}]
    assert slot_choice_issues(["bag", "one_piece"], choices) == []
    assert len(slot_choice_issues(["bag"], choices)) == 1


def test_router_parses_choice_and_preservation_in_one_call():
    llm = FakeLlm([{"task_type": "outfit_modify", "preserve_slots": ["bottom", "footwear"],
                   "target_slot": "top", "required_slots": [], "slot_choices": [CHOICE]}])
    outcome = LlmTaskRouter(llm).route("下装和鞋保留，换上衣，包或首饰至少一件", has_current_items=True)
    assert outcome.route.extracted["slot_choices"] == [CHOICE]
    assert not outcome.route.extracted.get("required_slots")
    assert outcome.route.extracted["preserve_slots"] == ["bottom", "footwear"]
    assert llm.call_count == 1


def test_non_modify_preservation_hint_is_dropped_without_route_retry():
    llm = FakeLlm([{
        "task_type": "item_advice", "goal": "围绕指定手袋搭配",
        "preserve_slots": ["bag"], "required_slots": ["bag", "one_piece", "footwear"],
    }])
    outcome = LlmTaskRouter(llm).route("围绕这只手袋给三套裙装与鞋的组合，保留这个包", has_anchor_item=True)
    assert outcome.route.task_type is TaskType.ITEM_ADVICE
    assert "preserve_slots" not in outcome.route.extracted
    assert outcome.route.extracted["semantic_metadata_warnings"] == [{
        "code": "non_modify_preserve_slots_dropped", "field": "preserve_slots", "count": 1,
    }]
    assert llm.call_count == 1


def test_conditional_attributes_do_not_force_both_or_options():
    constraint = {"slot": "bag", "source_text": "小包", "include_any": ["small"], "exclude_any": []}
    goal = {"slot": "bag", "source_text": "小包", "goal": "小巧", "priority": "required",
            "evidence_basis": "visible_assessment"}
    choice = {"source_text": "小包或首饰", "slots": ["bag", "accessory"]}
    outcome = LlmTaskRouter(FakeLlm([{"task_type": "outfit_recommend", "slot_choices": [choice],
        "item_constraints": [constraint], "fit_goals": [goal]}])).route("必须有小包或首饰")
    assert not outcome.route.extracted["required_slots"]
    env = _environment()
    items = [item for item in env.wardrobe_items if item.item_id == "accessory"]
    assert semantic_constraint_issues(items, [constraint], slot_choices=[choice]) == []
    assert semantic_constraint_issues(items, [constraint], slot_choices=[choice], required_slots=["bag"])


@pytest.mark.parametrize("choice", [
    {"source_text": "虚构要求", "slots": ["bag", "accessory"]},
    {"source_text": CHOICE["source_text"], "slots": ["bag", "bag"]},
    {"source_text": CHOICE["source_text"], "slots": ["bag", "PRIVATE_INJECTION"]},
])
def test_invalid_choices_fail_closed_with_bounded_repair(choice):
    llm = FakeLlm([{"task_type": "outfit_recommend", "slot_choices": [choice]}] * 2)
    with pytest.raises(ValueError) as raised:
        LlmTaskRouter(llm).route(CHOICE["source_text"])
    assert llm.call_count == raised.value.llm_usage["logical_calls"] == 2
    assert "PRIVATE_INJECTION" not in str(raised.value.llm_usage)
    assert "PRIVATE_INJECTION" not in llm.calls[1]["user"]


def test_repair_reports_only_safe_schema_paths_not_values():
    llm = FakeLlm([{"task_type": "outfit_modify", "fit_goals": [{"slot": "PRIVATE_VALUE"}]},
                   {"task_type": "outfit_modify"}])
    outcome = LlmTaskRouter(llm).route("替换上衣")
    issues = outcome.llm_usage["call_timings"][0]["validation_issues"]
    assert any(row["field"].startswith("fit_goals.0") for row in issues)
    assert "PRIVATE_VALUE" not in str(issues) and "PRIVATE_VALUE" not in llm.calls[1]["user"]


@pytest.mark.parametrize("agent", ["research", "stylist", "extension", "stylist_batch", "critic_batch"])
def test_choices_and_preservation_survive_context_visibility(agent):
    state = {"request": CHOICE["source_text"], "semantic_slot_choices": [CHOICE],
             "semantic_preserve_slots": ["footwear"]}
    context = ContextAssembler().assemble(agent, state)
    bundle = PromptAssembler(instructions_root=INSTRUCTIONS).build(agent, context, [])
    assert "每组 slots 至少实际包含一种" in bundle.model_user_message
    assert CHOICE["source_text"] not in bundle.system_text
    assert "base_draft" in bundle.model_user_message


def test_gate_requires_any_option_and_preserves_original_ids():
    env = _environment()
    gate = make_environment_gate(env)
    ids = ["top-1", "bottom-1", "shoe-1"]
    state = {**_state(), "semantic_required_slots": [], "semantic_slot_choices": [CHOICE]}
    for support, expected in [(None, False), ("bag", True), ("accessory", True)]:
        outfit = env.snapshot_outfit("draft", ids + ([support] if support else []))
        assert gate({**state, "working_draft": Draft(outfit=outfit, layers={})})["environment_valid"] is expected
    base = Draft(outfit=env.snapshot_outfit("base", ids), layers={})
    state = {**state, "task_type": "outfit_modify", "base_draft": base,
             "semantic_preserve_slots": ["bottom", "footwear"]}
    changed_top = env.snapshot_outfit("new", ["top-2", "bottom-1", "shoe-1", "bag"])
    assert not gate({**state, "request": "只加一个包", "working_draft": Draft(
        outfit=changed_top, layers={},
    )})["environment_valid"]
    state["request"] = "换件上衣，包或首饰至少一件，裤子和鞋不换"
    for changed, expected in [(["top-2", "bottom-1", "shoe-1", "bag"], True),
                              (["top-2", "bottom-2", "shoe-1", "bag"], False)]:
        assert gate({**state, "working_draft": Draft(outfit=env.snapshot_outfit("new", changed), layers={})})[
            "environment_valid"] is expected


def test_fill_uses_one_available_choice_not_all():
    env = _environment()
    env.wardrobe_items = [item for item in env.wardrobe_items if infer_slot(item.item_type) != "accessory"]
    state = {**_state(), "semantic_required_slots": [], "semantic_slot_choices": [CHOICE]}
    runner = BatchRecommendationRunner(runtime=None, environment=env)
    entries = runner._deterministic_fill(state, [], target=3, enforce_core_diversity=False)
    assert len(entries) == 3 and all("bag" in entry["item_ids"] for entry in entries)
    env.wardrobe_items = [item for item in env.wardrobe_items if infer_slot(item.item_type) != "bag"]
    runner = BatchRecommendationRunner(runtime=None, environment=env)
    assert runner._deterministic_fill(state, [], target=3, enforce_core_diversity=False) == []


def test_reviewer_rejects_false_supported_claim_for_missing_choice():
    env = _environment()
    ids = ["top-1", "bottom-1", "shoe-1"]
    llm = FakeLlm([_reviews(True, item_sets=[ids], requirement_count=1)])
    runtime = StyleForgeHarness(llm=llm, environment=env).runtime
    candidate = {"item_ids": ids, "outfit": env.snapshot_outfit("candidate", ids)}
    result = BatchOutfitReviewer(runtime, []).review(
        {"request": CHOICE["source_text"], "semantic_slot_choices": [CHOICE]}, [candidate], None,
    )
    assert not result[0].approved
    assert candidate["_review_fact_status"] == "verified"
    assert candidate["_review_assessment"]["constraint_status"] == "violated"
    assert runtime.model_calls == 1


@pytest.mark.parametrize("alternate_top,expected", [("top-2", 2), ("top-1", 1)])
def test_final_recommendation_rechecks_choices_even_for_approved_candidates(alternate_top, expected):
    env = _environment()
    ids = ["top-1", "bottom-1", "shoe-1"]
    candidates = [{"item_ids": selected, "status": "STAGED", "environment_valid": True}
                  for selected in [ids, ids + ["bag"], [alternate_top, *ids[1:], "accessory"]]]
    workflow = object.__new__(MultiTaskWorkflow)
    output = workflow._agentic_recommend_to_result(TaskExecutionInput(user_id="u", request=CHOICE["source_text"]),
        {"status": "done", "candidates": candidates, "semantic_slot_choices": [CHOICE]},
        {item.item_id: item.item_type for item in env.wardrobe_items})
    result = output["structured_result"]
    assert result["returned_outfit_count"] == expected
    assert all({"bag", "accessory"} & set(row["item_ids"]) for row in result["recommendations"])


def test_item_advice_boundary_checks_each_outfit_choice():
    env = _environment()
    cards = {infer_slot(item.item_type): [item_summary(item)] for item in env.wardrobe_items}
    anchor = item_summary(env.wardrobe_items[0])
    agent1 = Agent1TaskOutput(task_type=TaskType.ITEM_ADVICE, intent_summary="造型", facts={
        "anchor_item": anchor, "compatible_items_by_slot": cards, "semantic_slot_choices": [CHOICE]},
        candidate_item_ids=[item.item_id for item in env.wardrobe_items])
    for support, expected in [(None, True), ("bag", False), ("accessory", False)]:
        ids = [anchor["item_id"], "bottom-1", "shoe-1"] + ([support] if support else [])
        issues = _validate_item_advice(agent1, {"status": "completed", "anchor_item": anchor,
                                               "sample_outfits": [{"item_ids": ids}]})
        assert bool(issues) is expected


def test_runtime_accounts_failed_provider_diagnostics_and_unknown_costs():
    error = LlmInvalidJson("PRIVATE_JSON", diagnostics=LlmCallDiagnostics(
        model="fake", prompt_version="", latency_ms=100, retries=2, provider_attempts=3,
        prompt_tokens=100, completion_tokens=20))
    env = _environment()
    runtime = StyleForgeHarness(llm=FakeLlm([error, LlmUnavailable("PRIVATE_NETWORK")]), environment=env).runtime
    for expected in [LlmInvalidJson, LlmUnavailable]:
        with runtime.llm_scope("extension_closing"), pytest.raises(expected):
            runtime.llm.chat_json(system="PRIVATE_SYSTEM", user="PRIVATE_USER", json_schema={})
    usage = runtime.llm_usage
    assert usage["logical_calls"] == 2 and usage["provider_attempts"] == 3
    assert usage["provider_retries"] == 2 and usage["total_tokens"] == 120
    assert usage["provider_diagnostics_complete"] is False
    assert usage["call_timings"][-1]["prompt_tokens"] is None
    assert "PRIVATE" not in str(usage)


@pytest.mark.parametrize("task_type", [value.value for value in TaskType])
def test_workflow_failures_preserve_route_runtime_and_journal_usage(db_dsn, monkeypatch, task_type):
    initialize_database(db_dsn)
    env = _environment()
    with database_session(db_dsn) as connection:
        upsert_items(connection, env.wardrobe_items, "usage-test")
        add_items(connection, "u", [item.item_id for item in env.wardrobe_items])
    error = LlmInvalidJson("PRIVATE_FAILURE", diagnostics=LlmCallDiagnostics(
        model="fake", prompt_version="", latency_ms=80, provider_attempts=3, retries=2,
        prompt_tokens=30, completion_tokens=20))
    llm = FakeLlm([{"task_type": task_type}, error])
    workflow = MultiTaskWorkflow(database_path=db_dsn, knowledge_root=Path("knowledge"), llm_client=llm,
        semantic_router=LlmTaskRouter(llm))
    real_harness = workflow._harness

    def failing_harness(*args, **kwargs):
        harness = real_harness(*args, **kwargs)

        def fail(state, *, plan=None):
            del plan
            with harness.runtime.llm_scope("forced_failure"):
                harness.runtime.llm.chat_json(system="PRIVATE_SYSTEM", user="PRIVATE_USER", json_schema={})

        harness.invoke = fail
        harness.invoke_master = fail
        return harness

    journals = []
    real_record = workflow._record_task_failure

    def record(**kwargs):
        journals.append(kwargs["run_id"])
        real_record(**kwargs)

    monkeypatch.setattr(workflow, "_harness", failing_harness)
    monkeypatch.setattr(workflow, "_record_task_failure", record)
    request = TaskExecutionInput(user_id="u", request="本轮请求", current_item_ids=["top-1", "bottom-1", "shoe-1"])
    with pytest.raises(LlmInvalidJson) as raised:
        workflow.execute(request)
    failure = _execution_failure_payload(raised.value)
    usage = failure["llm_usage"]["foreground"]
    assert failure["task_type"] == task_type
    assert usage["logical_calls"] == 2 and usage["provider_attempts"] == 4
    assert usage["total_tokens"] == 50
    assert usage["by_agent"] == {"semantic_router": 1, "forced_failure": 1}
    assert "PRIVATE" not in str(usage)
    with database_session(db_dsn) as connection:
        journal = get_task_run(connection, user_id="u", run_id=journals[-1])
    assert journal["diagnostics"]["llm"]["logical_calls"] == 2
    assert journal["context_pack"] and journal["status"] == "failed"


def test_api_error_discloses_only_safe_aggregate_usage():
    import asyncio
    import json
    from starlette.requests import Request
    from styleforge.api import styleforge_error_handler
    from styleforge.common.errors import ErrorCode, StyleForgeError

    cause = LlmUnavailable("PRIVATE_PROVIDER_ERROR")
    cause.llm_usage = {"logical_calls": 4, "provider_attempts": 6, "total_tokens": 100,
                       "provider_diagnostics_complete": False, "call_timings": [{"prompt": "PRIVATE_PROMPT"}],
                       "unknown": "PRIVATE_SECRET"}
    error = StyleForgeError(code=ErrorCode.LLM_UNAVAILABLE, status_code=503, message="模型暂不可用")
    error.__cause__ = cause
    request = Request({"type": "http", "method": "POST", "path": "/tasks/execute", "headers": []})
    response = asyncio.run(styleforge_error_handler(request, error))
    payload = json.loads(response.body)
    usage = payload["error"]["details"]["llm_usage"]["foreground"]
    assert usage["logical_calls"] == 4 and usage["provider_attempts"] == 6
    assert usage["provider_diagnostics_complete"] is False
    assert "PRIVATE" not in str(payload) and "call_timings" not in usage


def test_eval_aggregation_keeps_failure_timings_and_completeness():
    entries = [{"logical_calls": 1, "provider_attempts": 1, "provider_diagnostics_complete": True,
                "call_timings": [{"status": "completed", "duration_ms": 100}]},
               {"logical_calls": 1, "provider_attempts": 0, "provider_diagnostics_complete": False,
                "call_timings": [{"status": "failed", "prompt_tokens": None}]}]
    usage = _sum_usage(entries, groups=("logical_calls", "provider_attempts"))
    assert usage["logical_calls"] == 2 and usage["provider_attempts"] == 1
    assert usage["provider_diagnostics_complete"] is False
    assert [row["status"] for row in usage["call_timings"]] == ["completed", "failed"]


def test_route_endpoint_keeps_anchor_context_and_safe_failed_costs(monkeypatch):
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    from styleforge import api

    llm = FakeLlm([{"task_type": "item_advice"}, {"task_type": "PRIVATE_OUTPUT"},
                   {"task_type": "PRIVATE_OUTPUT"}])
    workflow = SimpleNamespace(semantic_router=LlmTaskRouter(llm), agent_model_call_timeout_seconds=5,
                              agent_model_call_limit=9)
    monkeypatch.setattr(api, "get_multi_task_workflow", lambda: workflow)
    client = TestClient(api.app)
    response = client.post("/tasks/route", json={"user_id": "u", "request": "围绕它给三套", "has_anchor_item": True})
    assert response.status_code == 200 and response.json()["task_type"] == "item_advice"
    assert '"anchor_item_selected": true' in llm.calls[0]["user"]
    response = client.post("/tasks/route", json={"user_id": "u", "request": "普通搭配"})
    assert response.status_code == 502
    assert response.json()["error"]["details"]["llm_usage"]["foreground"]["logical_calls"] == 2
    assert "PRIVATE_OUTPUT" not in str(response.json())
