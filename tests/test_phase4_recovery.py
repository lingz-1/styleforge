from copy import deepcopy
import pytest

from styleforge.agentic.agents.critic.graph import make_critic_node
from styleforge.agentic.batch_recommendation import _constraint_safe_degraded_candidate
from styleforge.agentic.master_orchestrator import compile_master_plan
from styleforge.agentic.outfit_review import _visible_comfort_indices
from styleforge.models.task import TaskExecutionInput
from styleforge.models.task_session import TaskSessionState
from styleforge.orchestration.task_router import TaskType, build_task_route
from styleforge.agentic.task_spec import TaskSpec
from styleforge.workflow.task_workflow import MultiTaskWorkflow, _resolve_anchor_confirmation
from tests.helpers import make_item
from tests.test_single_candidate_review import _reviews, _setup


def test_modify_duplicate_indices_repair_without_selecting_a_duplicate():
    bad = _reviews(9, 4)
    bad["reviews"][1]["candidate_index"] = 1
    plan = compile_master_plan(task_type="outfit_modify")
    harness, llm, state, _ = _setup([bad, _reviews(7)], max_model_calls=plan.max_model_calls)
    harness.runtime.model_calls = 3
    result = make_critic_node(harness.runtime)(state)
    assert result["critic_result"].dimension_scores.wearability == 7
    assert result["critic_diagnostics"][-1]["protocol_repair"] == "completed"
    assert len(llm.calls) == 2


def test_confirmation_handles_compound_color_without_relaxing_function():
    shoe = make_item("selected", "shoes", "Running Sneakers - Black/White", "white")
    state = TaskSessionState(task_type="item_advice", anchor_item_ids=["selected"],
                             pending_field="anchor_description_conflict")
    color = dict(slot="footwear", source_text="黑色运动鞋",
                 include_any=["black sneaker", "black sneakers", "黑色运动鞋"], exclude_any=[])
    function = dict(color, source_text="黑色防水鞋", include_any=["black waterproof shoes"])
    excluded = dict(color, exclude_any=["white"])
    wrong_type = dict(color, source_text="黑色雨靴", include_any=["black rain boots"])
    rules = [color, function, excluded, wrong_type]
    spec = TaskSpec.from_semantics(
        "黑色运动鞋还能怎么穿？",
        "item_advice",
        "围绕黑色运动鞋搭配",
        {"item_constraints": deepcopy(rules)},
    ).model_dump(mode="json")
    route = build_task_route(
        TaskType.ITEM_ADVICE,
        extracted={"item_constraints":deepcopy(rules), "task_spec": spec},
    )
    task = TaskExecutionInput(user_id="u", request="这件别换掉就行。", item_id="selected")
    _resolve_anchor_confirmation(task, state, route, [shoe])
    assert route.extracted["item_constraints"] == rules[1:]
    assert route.extracted["confirmed_anchor_id"] == "selected"
    confirmed = TaskSpec.model_validate(route.extracted["task_spec"])
    assert confirmed.confirmed_anchor_id == "selected"
    assert "黑色" not in confirmed.request and "黑色" not in confirmed.goal
    assert any("保留已确认的锚点单品" in value and shoe.name in value
               for value in confirmed.requirements)


def test_confirmation_removes_english_disputed_color_from_semantic_fields():
    shoe = make_item("selected", "shoes", "Running Sneakers - White", "white")
    state = TaskSessionState(task_type="item_advice", anchor_item_ids=["selected"],
                             pending_field="anchor_description_conflict")
    rule = dict(
        slot="footwear",
        source_text="black sneakers",
        include_any=["black sneaker", "black sneakers"],
        exclude_any=[],
    )
    spec = TaskSpec.from_semantics(
        "Can I style black sneakers for a relaxed weekend look?",
        "item_advice",
        "Build relaxed weekend outfits around black sneakers",
        {"item_constraints": [deepcopy(rule)]},
    ).model_dump(mode="json")
    route = build_task_route(
        TaskType.ITEM_ADVICE,
        extracted={"item_constraints": [deepcopy(rule)], "task_spec": spec},
    )
    task = TaskExecutionInput(user_id="u", request="这件别换掉就行。", item_id="selected")

    _resolve_anchor_confirmation(task, state, route, [shoe])

    confirmed = TaskSpec.model_validate(route.extracted["task_spec"])
    assert route.extracted["item_constraints"] == []
    assert "black" not in confirmed.request.casefold()
    assert "black" not in confirmed.goal.casefold()
    assert all("black" not in value.casefold() for value in confirmed.requirements)
    assert confirmed.confirmed_anchor_id == "selected"


def test_soft_standing_unknown_does_not_relax_other_requirements():
    phrase = "要站着讲三个小时"
    goal = dict(source_text=phrase, evidence_basis="visible_assessment", slot="outfit")
    state = {"semantic_fit_goals":[goal]}
    assert _visible_comfort_indices(state, ["志愿讲解", phrase]) == {1}
    assert not _visible_comfort_indices(state, [phrase])
    for source in ("久站必须穿防滑鞋", "站三个小时还要防水", "要上台展示"):
        assert not _visible_comfort_indices(
            {"semantic_fit_goals":[dict(goal, source_text=source)]}, ["场合", source])
    state["semantic_item_constraints"] = [dict(source_text=phrase)]
    assert not _visible_comfort_indices(state, ["志愿讲解", phrase])
    assessment = dict(protocol_status="valid", constraint_status="unknown")
    candidate = dict(_review_assessment=assessment, _review_fact_status="verified",
                     _only_visible_comfort_unknown=True)
    assert _constraint_safe_degraded_candidate(candidate)
    assessment["constraint_status"] = "violated"
    assert not _constraint_safe_degraded_candidate(candidate)


def test_seated_comfort_is_independent_of_presentation_and_material_evidence():
    phrase = "后面还得坐很久"
    goal = dict(source_text=phrase, slot="outfit", evidence_basis="visible_assessment")
    requirements = ["答辩穿搭", "要上台展示", phrase]
    state = {"semantic_fit_goals":[goal,dict(goal, capability="comfort"),
                                   dict(goal, source_text=requirements[1])]}
    assert _visible_comfort_indices(state, requirements) == {2}
    state["semantic_fit_goals"].append(dict(goal, evidence_basis="product_verification"))
    assert not _visible_comfort_indices(state, requirements)


@pytest.mark.parametrize("source", ["要站着讲三个小时", "后面还得坐很久"])
def test_advisory_comfort_uncertainty_reaches_user_only_as_degraded(source):
    from styleforge.agentic.harness import StyleForgeHarness
    from tests.test_agentic_batch_recommendation import (
        _environment, _state, _reviews as batch_reviews, _tool, FakeLlm, _INSTRUCTIONS,
    )
    env = _environment()
    ids = [[f"top-{i}", f"bottom-{i}", f"shoe-{i}"] for i in range(1, 4)]
    response = batch_reviews(False, False, False, item_sets=ids, requirement_count=2)
    for review in response["reviews"]:
        review["intent_checks"][1].update(status="unknown", evidence="舒适性仍需试穿")
        review["issues"] = ["舒适性仍需试穿"]
    llm = FakeLlm([({"decision_summary":"生成", "control":"CONTINUE"}, [_tool(i) for i in ids]), response])
    harness = StyleForgeHarness(llm=llm, environment=env, instructions_root=_INSTRUCTIONS,
                                max_model_calls=2, target_candidates=3)
    state = dict(_state(), request="明天去讲解，" + source, semantic_fit_goals=[
        dict(source_text=source, goal="舒适", evidence_basis="visible_assessment", slot="outfit", priority="required")])
    outcome = harness.invoke_batch_recommend(state, target_candidates=3)
    assert len(outcome["candidates"]) == 3
    assert all(c["_only_visible_comfort_unknown"] and c["status"] == "DEGRADED_ACCEPTED"
               for c in outcome["candidates"])
    workflow = object.__new__(MultiTaskWorkflow)
    task = TaskExecutionInput(user_id="u", request=state["request"], max_results=3)
    result = workflow._agentic_recommend_to_result(
        task, outcome, {i.item_id:i.item_type for i in env.wardrobe_items})["structured_result"]
    assert result["available_outfit_count"] == 0 and result["usable_outfit_count"] == 3
    for outfit in result["recommendations"]:
        assert "试穿" in outfit["degraded_reason"]
        assert ("坐下" if "坐" in source else "试走") in "".join(outfit["reasons"])
