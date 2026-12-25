"""Regression coverage for single-outfit generation and targeted editing."""

import pytest

from styleforge.agentic.context.assembler import ContextAssembler
from styleforge.agentic.context.prompt_assembler import PromptAssembler
from styleforge.agentic.environment import Draft, Environment
from styleforge.agentic.runtime.capability_registry import CapabilityRegistry
from styleforge.agentic.runtime.tool_runtime import STATUS_OK, ToolRuntime
from styleforge.agentic.task_spec import TaskSpec
from styleforge.agentic.tools.local_tools import register_local_tools
from styleforge.models.agentic_contract import EnvironmentFacts, OutfitSnapshot
from tests.helpers import make_item


@pytest.fixture
def runtime():
    items = [
        make_item("shirt", "top", "白衬衫"),
        make_item("trousers", "pants", "黑西裤"),
        make_item("loafers", "shoes", "乐福鞋"),
        make_item("boots", "shoes", "防滑短靴"),
        make_item("coat", "outwear", "防水外套"),
        make_item("dress", "dress", "连衣裙"),
    ]
    registry = CapabilityRegistry()
    env = Environment(connection=None, wardrobe_items=items, facts=EnvironmentFacts())
    register_local_tools(registry, env)
    return ToolRuntime(registry)


def _state(request, required, task="outfit_recommend"):
    base = Draft(outfit=OutfitSnapshot(outfit_id="base", item_ids=[], items=[]), layers={})
    spec = TaskSpec(request=request, goal=request, task_type=task, required_slots=required)
    return {**spec.state_fields(), "base_draft": base, "working_draft": base,
            "auto_submit_after_modify": True}


def _add(runtime, state, ids):
    result = runtime.execute(
        "modify_outfit", {"plan": {"ops": [{"action": "add", "item_id": key} for key in ids]}},
        state=state, agent="stylist",
    )
    assert result.status == STATUS_OK, result.observation
    return result.state_updates


def test_recommend_replayed_partial_draft_adds_only_new_items(runtime):
    state = _state("推荐一套日常搭配", ("footwear",))
    state.update(_add(runtime, state, ["shirt"]))
    updated = _add(runtime, state, ["shirt", "trousers", "boots"])
    assert updated["working_draft"].outfit.item_ids == ["shirt", "trousers", "boots"]


def test_identical_add_in_a_single_recommendation_is_idempotent(runtime):
    state = _state("搭一套", ())
    updated = _add(runtime, state, ["shirt", "trousers", "shirt", "boots"])
    assert updated["working_draft"].outfit.item_ids == ["shirt", "trousers", "boots"]


@pytest.mark.parametrize(("request_text", "required", "item_ids"), [
    ("明天见客户，搭一套专业但不刻板的通勤穿搭，鞋要适合久站",
     ("footwear",), ["shirt", "trousers", "loafers"]),
    ("明天有雨而且降温，搭一套防水防滑的通勤穿搭",
     ("outerwear", "footwear"), ["shirt", "trousers", "boots", "coat"]),
    ("搭一套约会穿搭，鞋子要好走", ("footwear",), ["dress", "loafers"]),
])
def test_recommend_required_slots_are_inclusive(runtime, request_text, required, item_ids):
    state = _state(request_text, required)
    updated = _add(runtime, state, item_ids)
    assert set(updated["working_draft"].outfit.item_ids) == set(item_ids)
    assert state["base_draft"].outfit.item_ids == []
    prompt = PromptAssembler(instructions_root=".")._runtime_context(
        ContextAssembler().assemble("stylist", state)
    )
    assert "完整搭配" in prompt and "附加要求" in prompt
    assert "放回原搭配" not in prompt


def test_modify_keeps_the_original_target_boundary(runtime):
    state = _state("搭一套通勤装", ("footwear",))
    draft = _add(runtime, state, ["shirt", "trousers", "loafers"])["working_draft"]
    state = _state("只换鞋", ("footwear",), task="outfit_modify")
    state.update(base_draft=draft, working_draft=draft, semantic_target_slots=["footwear"])
    changed = _add(runtime, state, ["boots", "coat"])["working_draft"]
    assert set(changed.outfit.item_ids) == {"shirt", "trousers", "boots"}


def test_batch_candidates_remain_independent(runtime):
    state = _state("给我两套搭配，鞋要好走", ("footwear",))
    state["batch_candidate_mode"] = True
    first = ["shirt", "trousers", "loafers"]
    second = ["dress", "boots"]
    state.update(_add(runtime, state, first))
    state.update(_add(runtime, state, second))
    assert [set(d.outfit.item_ids) for d in state["batch_drafts"]] == [set(first), set(second)]
    assert state["working_draft"].outfit.item_ids == []
