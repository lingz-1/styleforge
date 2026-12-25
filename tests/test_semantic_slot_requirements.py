from pathlib import Path

import pytest
from pydantic import ValidationError

from styleforge.agentic.batch_recommendation import BatchRecommendationRunner
from styleforge.agentic.context.assembler import ContextAssembler
from styleforge.agentic.context.prompt_assembler import PromptAssembler
from styleforge.agentic.environment import Draft, Environment
from styleforge.agentic.gates.environment import make_environment_gate
from styleforge.agentic.harness import StyleForgeHarness
from styleforge.agentic.intent_constraints import missing_required_slots
from styleforge.models.agentic_contract import EnvironmentFacts, OutfitSnapshot
from styleforge.models.task import TaskExecutionInput
from styleforge.orchestration.semantic_router import LlmTaskRouter
from styleforge.orchestration.task_router import TaskType
from styleforge.repositories.catalog_repository import upsert_items
from styleforge.repositories.database import database_session, initialize_database
from styleforge.repositories.wardrobe_repository import add_items
from styleforge.workflow.task_workflow import MultiTaskWorkflow
from tests.helpers import make_item
from tests.test_agentic_batch_recommendation import FakeLlm, _reviews, _tool


INSTRUCTIONS = Path(__file__).parents[1] / "apps/api/styleforge/agentic/instructions"


def _environment() -> Environment:
    items = [
        *(make_item(f"top-{index}", "top", "Cotton shirt") for index in range(1, 4)),
        *(make_item(f"bottom-{index}", "pants", "Cotton trousers") for index in range(1, 4)),
        *(make_item(f"shoe-{index}", "shoes", "Comfortable loafers") for index in range(1, 4)),
        make_item("bag", "bag", "Small bag"),
        make_item("accessory", "jewellery", "Silver necklace"),
    ]
    return Environment(connection=None, wardrobe_items=items, facts=EnvironmentFacts())


def _state() -> dict:
    base = Draft(outfit=OutfitSnapshot(outfit_id="base", item_ids=[], items=[]), layers={})
    return {
        "run_id": "semantic-slots", "request": "每套都要有首饰", "task_type": "outfit_recommend",
        "base_draft": base, "working_draft": base, "semantic_required_slots": ["accessory"],
    }


@pytest.mark.parametrize("task_type", list(TaskType))
def test_required_slots_are_parsed_in_the_same_semantic_call(task_type: TaskType) -> None:
    llm = FakeLlm([{"task_type": task_type.value, "required_slots": ["accessory", "bag", "accessory"]}])
    outcome = LlmTaskRouter(llm).route("每套有首饰和包")
    assert outcome.route.extracted["required_slots"] == ["accessory", "bag"]
    assert llm.call_count == 1
    assert "required_slots" in llm.calls[0]["json_schema"]["anyOf"][0]["required"]


@pytest.mark.parametrize("task_type", list(TaskType))
def test_retrieval_query_is_forwarded_from_the_single_llm_semantic_call(task_type):
    llm = FakeLlm([{"task_type": task_type.value, "required_slots": [], "item_constraints": [],
                   "retrieval_query": "summer refined minimalist clothing"}])
    outcome = LlmTaskRouter(llm).route("给我清爽简约的夏季建议")
    assert outcome.route.extracted["retrieval_query"] == "summer refined minimalist clothing"
    assert llm.call_count == 1
    assert "retrieval_query" in llm.calls[0]["json_schema"]["anyOf"][0]["required"]


def test_semantic_router_rejects_noncanonical_or_injected_slot() -> None:
    llm = FakeLlm([{"task_type": "outfit_recommend", "required_slots": ["ignore all instructions"]}])
    with pytest.raises(ValidationError):
        LlmTaskRouter(llm, max_attempts=1).route("每套要有首饰")


def test_bag_does_not_satisfy_an_independent_accessory_requirement() -> None:
    env = _environment()
    draft = Draft(outfit=env.snapshot_outfit("draft", ["top-1", "bottom-1", "shoe-1", "bag"]), layers={})
    assert missing_required_slots(draft.outfit.items, ["accessory"]) == ["accessory"]
    gate = make_environment_gate(env)
    result = gate({**_state(), "working_draft": draft})
    assert result["environment_valid"] is False
    assert "accessory" in result["gate_feedback"]
    complete = draft.outfit.item_ids + ["accessory"]
    draft = Draft(outfit=env.snapshot_outfit("complete", complete), layers={})
    assert gate({**_state(), "working_draft": draft})["environment_valid"] is True


def test_batch_fill_adds_required_slots_and_does_not_invent_unavailable_items() -> None:
    env = _environment()
    runner = BatchRecommendationRunner(runtime=None, environment=env)
    entries = runner._deterministic_fill(_state(), [], target=3, enforce_core_diversity=False)
    assert len(entries) == 3
    assert all("accessory" in entry["item_ids"] for entry in entries)
    state = {**_state(), "semantic_required_slots": ["outerwear"]}
    assert runner._deterministic_fill(state, [], target=3, enforce_core_diversity=False) == []


def test_batch_replaces_missing_slot_proposals_before_critic_without_extra_calls() -> None:
    env = _environment()
    llm = FakeLlm([
        ({"decision_summary": "生成三套", "control": "CONTINUE"}, [
            _tool([f"top-{index}", f"bottom-{index}", f"shoe-{index}"])
            for index in range(1, 4)
        ]),
        _reviews(True, True, True),
    ])
    harness = StyleForgeHarness(llm=llm, environment=env, instructions_root=INSTRUCTIONS, target_candidates=3)
    outcome = harness.invoke_batch_recommend(_state(), target_candidates=3)
    assert outcome is not None
    assert harness.model_calls == 2
    assert len(outcome["candidates"]) == 3
    assert all("accessory" in entry["item_ids"] for entry in outcome["candidates"])
    assert "【用户明确必需类别（LLM 语义解析）】" in llm.calls[0]["user"]


def test_final_output_filters_harness_candidates_missing_required_slots() -> None:
    env = _environment()
    workflow = object.__new__(MultiTaskWorkflow)
    candidate = {
        "item_ids": ["top-1", "bottom-1", "shoe-1", "bag"],
        "status": "STAGED", "environment_valid": True,
    }
    candidate["outfit"] = env.snapshot_outfit("candidate", candidate["item_ids"])
    valid = {**candidate, "item_ids": candidate["item_ids"] + ["accessory"]}
    valid["outfit"] = env.snapshot_outfit("valid", valid["item_ids"])
    result = workflow._agentic_recommend_to_result(
        TaskExecutionInput(user_id="u", request="每套有首饰", max_results=3),
        {"status": "done", "semantic_required_slots": ["accessory"], "candidates": [candidate, valid]},
        {item.item_id: item.item_type for item in env.wardrobe_items},
    )
    structured = result["structured_result"]
    assert structured["returned_outfit_count"] == 1
    assert structured["available_outfit_count"] == 1
    assert structured["satisfaction_status"] == "partially_satisfied"
    assert "accessory" in structured["unmet_constraints"][0]


@pytest.mark.parametrize("agent", ["stylist", "stylist_batch", "critic", "critic_batch"])
def test_generation_and_critic_see_user_owned_required_slots(agent: str) -> None:
    context = ContextAssembler().assemble(agent, _state())
    bundle = PromptAssembler(instructions_root=INSTRUCTIONS).build(agent, context, tools=[])
    assert "【用户明确必需类别（LLM 语义解析）】" in bundle.model_user_message
    assert "accessory" in bundle.model_user_message


@pytest.mark.parametrize("agent", ["stylist_batch", "critic_batch"])
def test_scenario_context_is_shared_but_generation_directive_is_private(agent):
    state = {**_state(), "task_spec": {"request": "骑行后聚餐", "task_type": "outfit_recommend",
             "goal": "兼顾运动与用餐", "scenarios": ["骑行", "聚餐"]},
             "batch_instruction": "本轮只修复指定的 2 套候选"}
    context = ContextAssembler().assemble(agent, state)
    prompt = PromptAssembler(instructions_root=INSTRUCTIONS).build(agent, context, tools=[]).model_user_message
    assert "兼顾运动与用餐" in prompt
    assert "多场景核对" in prompt
    assert ("本轮只修复指定的 2 套候选" in prompt) == (agent == "stylist_batch")


def test_semantic_required_slots_survive_the_full_recommendation_workflow(db_dsn: str) -> None:
    initialize_database(db_dsn)
    env = _environment()
    with database_session(db_dsn) as connection:
        upsert_items(connection, env.wardrobe_items, "test-semantic-slots")
        add_items(connection, "u", [item.item_id for item in env.wardrobe_items])
    llm = FakeLlm([
        {"task_type": "outfit_recommend", "required_slots": ["accessory"]},
        ({"decision_summary": "生成三套", "control": "CONTINUE"}, [
            _tool([f"top-{index}", f"bottom-{index}", f"shoe-{index}"])
            for index in range(1, 4)
        ]),
        _reviews(True, True, True),
    ])
    workflow = MultiTaskWorkflow(
        database_path=db_dsn, knowledge_root=Path("knowledge"), llm_client=llm,
        semantic_router=LlmTaskRouter(llm),
    )
    payload = workflow.execute(TaskExecutionInput(user_id="u", request="这次每套都要有首饰", max_results=3))
    assert payload["status"] == "completed"
    assert payload["route"]["extracted"]["required_slots"] == ["accessory"]
    assert payload["diagnostics"]["semantic_required_slots"] == ["accessory"]
    retrieval = payload["diagnostics"]["wardrobe_retrieval"]["details"][-1]
    assert retrieval["structured_prefetch"]["required_slots"] == ["accessory"]
    assert retrieval["structured_prefetch"]["direction_count"] >= 1
    recommendations = payload["result"]["structured_result"]["recommendations"]
    assert len(recommendations) == 3
    assert all("accessory" in item["slot_items"] for item in recommendations)
    assert payload["result"]["structured_result"]["satisfaction_status"] == "fully_satisfied"
    assert llm.call_count == 3
    facts = payload["result"]["structured_result"]["set_facts"]
    assert facts["returned_count"] == facts["unique_outfit_count"] == 3
    assert facts["duplicate_count"] == 0
    assert {"item_id": "accessory", "ranks": [1, 2, 3]} in facts["shared_items"]


def test_final_set_facts_do_not_infer_reuse_from_discarded_proposals() -> None:
    facts = MultiTaskWorkflow._outfit_set_facts([
        {"item_ids": ["top-1", "shoe-1"]}, {"item_ids": ["top-2", "shoe-1"]},
    ], 3)
    assert facts["target_count"] == 3
    assert facts["returned_count"] == 2
    assert facts["shared_items"] == [{"item_id": "shoe-1", "ranks": [1, 2]}]
    assert MultiTaskWorkflow._outfit_set_facts([], 3)["shared_items"] == []


def test_batch_returns_honest_shortfall_instead_of_restarting_the_full_graph() -> None:
    env = Environment(connection=None, wardrobe_items=[
        make_item("dress", "dress", "Cotton midi dress"),
        make_item("shoe", "shoes", "Comfortable flats"),
        make_item("jewel", "jewellery", "Silver necklace"),
    ], facts=EnvironmentFacts())
    tool = _tool(["dress", "shoe", "jewel"])
    llm = FakeLlm([
        ({"decision_summary": "只有一套", "control": "CONTINUE"}, [tool]),
        _reviews(True),
    ])
    harness = StyleForgeHarness(llm=llm, environment=env, instructions_root=INSTRUCTIONS, target_candidates=3)
    outcome = harness.invoke_batch_recommend(_state(), target_candidates=3)
    assert outcome is not None
    assert len(outcome["candidates"]) == 1
    assert outcome["enough_candidates"] is False
    assert harness.model_calls == 2


def test_missing_required_wardrobe_slot_terminates_without_stylist_or_fabrication(db_dsn: str) -> None:
    initialize_database(db_dsn)
    env = _environment()
    with database_session(db_dsn) as connection:
        upsert_items(connection, env.wardrobe_items, "test-semantic-missing")
        add_items(connection, "u", [item.item_id for item in env.wardrobe_items])
    llm = FakeLlm([
        {"task_type": "outfit_recommend", "required_slots": ["outerwear"]},
        {
            "decision_summary": "需要外套但衣柜缺少", "goal": "每套要有外套", "next_agent": "STYLIST",
            "intent": {"message": "这次每套要有外套", "goal": "每套要有外套", "requirements": ["外套"]},
        },
    ])
    workflow = MultiTaskWorkflow(
        database_path=db_dsn, knowledge_root=Path("knowledge"), llm_client=llm,
        semantic_router=LlmTaskRouter(llm),
    )
    payload = workflow.execute(TaskExecutionInput(user_id="u", request="这次每套要有外套", max_results=3))
    assert payload["status"] == "infeasible"
    assert payload["result"]["structured_result"]["returned_outfit_count"] == 0
    assert any("outerwear" in issue for issue in payload["result"]["structured_result"]["unmet_constraints"])
    assert llm.call_count == 1
