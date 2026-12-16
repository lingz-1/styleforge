from copy import deepcopy
from time import perf_counter

import pytest
from pydantic import ValidationError

from styleforge.agentic.agents.critic.graph import make_critic_node
from styleforge.agentic.outfit_review import BatchOutfitReviewer
from styleforge.agentic.context.assembler import ContextAssembler
from styleforge.agentic.environment import Draft, Environment
from styleforge.agentic.harness import StyleForgeHarness
from styleforge.agentic.runtime.tool_runtime import ToolContext
from styleforge.agentic.task_spec import TaskSpec, intent_update
from styleforge.llm.client import LlmInvalidJson, LlmSchemaViolation, LlmUnavailable
from styleforge.models.agentic_contract import EnvironmentFacts, UserIntent
from styleforge.orchestration.semantic_router import LlmTaskRouter
from styleforge.orchestration.task_router import TaskType
from tests.helpers import make_item
from tests.llm.fake_llm import FakeLlm


def _runtime(script, **kwargs):
    environment = Environment(None, [make_item("dress", "dress", "Blue dress", "blue"),
                                     make_item("shoe", "shoes", "White shoe", "white")], EnvironmentFacts())
    llm = FakeLlm(script)
    harness = StyleForgeHarness(llm=llm, environment=environment, **kwargs)
    entries = [{"item_ids": ["dress", "shoe"], "outfit": environment.snapshot_outfit("look", ["dress", "shoe"])}]
    return harness.runtime, llm, entries


def _review(score=8):
    return {"reviews": [{"candidate_index": 1, "approved": True, "issues": [], "feedback": "",
                         "evidence_summary": "蓝白色彩呼应", "dimension_scores": [score] * 5,
                         "fact_check": {"item_indices": [1, 2], "missing_required_slots": []},
                         "intent_checks": [[0, "supported", [1, 2], "符合请求"]]}], "preference_order": [1]}


@pytest.mark.parametrize("task_type", list(TaskType))
def test_all_six_routes_supply_authoritative_snapshot(task_type):
    llm = FakeLlm([{"task_type": task_type.value, "goal": "模型解析的目标"}])
    route = LlmTaskRouter(llm).route("用户原话").route
    spec = TaskSpec.model_validate(route.extracted["task_spec"])
    assert llm.call_count == 1
    assert spec.request == "用户原话" and spec.goal == "模型解析的目标"
    assert spec.task_type == task_type.value
    proposal = UserIntent(message="错误原话", goal="下游新增目标", requirements=["新增要求"])
    assert intent_update(spec.state_fields(), proposal)["user_intent"] == spec.intent()


def test_task_snapshot_is_deeply_immutable_and_projections_are_independent():
    spec = TaskSpec.from_semantics("蓝色鞋子", "item_advice", "单品造型", {
        "required_slots": ["footwear"], "item_constraints": [{"slot": "footwear", "source_text": "蓝色鞋子",
        "include_any": ["blue"], "exclude_any": []}],
    })
    with pytest.raises(ValidationError):
        spec.goal = "变更"
    with pytest.raises(ValidationError):
        spec.item_constraints[0].include_any = ("red",)
    fields = spec.state_fields()
    fields["semantic_required_slots"].append("bag")
    assert fields["task_spec"]["required_slots"] == ["footwear"]
    assert spec.required_slots == ("footwear",)
    assert spec.state_fields()["semantic_required_slots"] == ["footwear"]


def test_all_prompt_roles_read_router_constraints_not_mutable_projections():
    spec = TaskSpec.from_semantics("保留蓝色鞋子", "outfit_modify", "保留鞋子", {"preserve_slots": ["footwear"]})
    state = {
        **spec.state_fields(),
        "semantic_preserve_slots": [],
        "request": "假请求",
        "goal": "下游改写的目标",
    }
    for agent in ("research", "stylist", "stylist_batch", "critic", "critic_batch", "extension"):
        context = ContextAssembler().assemble(agent, state)
        assert context.user_request == spec.request
        assert context.goal == spec.goal
        assert context.semantic_preserve_slots == ["footwear"]


def test_critic_receives_shared_preferences_but_no_private_trajectory():
    state = {"task_preferences": [{"content": "不喜欢高跟鞋"}],
             "tool_observations": [{"observation": "生成者私有过程"}], "grounding_context": {"city": "上海"}}
    for agent in ("stylist", "stylist_batch", "critic", "critic_batch", "extension"):
        context = ContextAssembler().assemble(agent, state)
        assert context.memories == state["task_preferences"]
        if agent.startswith("critic"):
            assert context.tool_observations == []


def test_review_repairs_duplicate_requirement_indices_without_changing_outfit():
    invalid = _review()
    invalid["reviews"][0]["intent_checks"] *= 2
    runtime, llm, entries = _runtime([invalid, _review()])
    before = entries[0]["outfit"].model_dump()
    diagnostics = []
    reviews = BatchOutfitReviewer(runtime, diagnostics).review({"request": "日常搭配"}, entries, None)
    assert reviews[0].approved and runtime.model_calls == 2
    assert entries[0]["outfit"].model_dump() == before
    assert entries[0]["_review_assessment"]["next_action"] == "accept"
    assert "审校协议修复" in llm.calls[1]["user"]
    assert diagnostics[-1]["protocol_attempts"] == 2


def test_schema_repair_diagnostic_preserves_validation_cause():
    invalid = _review()
    invalid["reviews"][0]["dimension_scores"] = [8, 8, 8, 8]
    runtime, _, entries = _runtime([invalid, _review()])
    diagnostics = []
    reviews = BatchOutfitReviewer(runtime, diagnostics).review({"request": "日常搭配"}, entries, None)
    assert reviews[0].approved
    assert diagnostics[0]["status"] == "schema_invalid"
    assert diagnostics[0]["error_type"] == "ValidationError"
    assert "CompactDimensionScores" in diagnostics[0]["error"]
    assert "Field required" in diagnostics[0]["error"]


@pytest.mark.parametrize(
    "error",
    [LlmInvalidJson("malformed critic JSON"), LlmSchemaViolation("critic schema mismatch")],
)
def test_critic_wire_failure_uses_bounded_protocol_repair(error):
    runtime, llm, entries = _runtime([error, _review()])
    diagnostics = []

    reviews = BatchOutfitReviewer(runtime, diagnostics).review(
        {"request": "日常搭配"}, entries, None,
    )

    assert reviews[0].approved
    assert runtime.model_calls == llm.call_count == 2
    assert diagnostics[0]["status"] == "schema_invalid"
    assert diagnostics[0]["error_type"] == type(error).__name__
    assert diagnostics[-1]["protocol_repair"] == "completed"


def test_oversized_optional_revision_directive_does_not_discard_quality_review():
    payload = _review()
    payload["reviews"][0]["revision_directive"] = {
        "preserve_slots": [],
        "replace_slots": ["top", "bottom", "footwear", "accessory"],
        "replacement_goals": ["a", "b", "c", "d"],
    }
    runtime, llm, entries = _runtime([payload])
    diagnostics = []

    reviews = BatchOutfitReviewer(runtime, diagnostics).review(
        {"request": "日常搭配"}, entries, None,
    )

    assert reviews[0].approved
    assert reviews[0].revision_directive is None
    assert runtime.model_calls == llm.call_count == 1
    assert diagnostics[0]["status"] == "completed"
    assert diagnostics[0]["wire_repairs"] == [{
        "candidate_index": 1,
        "field": "revision_directive",
        "repair": "drop_oversized_optional_directive",
    }]


def test_cross_scenario_penalty_triggers_protocol_repair():
    polluted = _review()
    polluted["reviews"][0]["feedback"] = "适合室内训练，但未覆盖运动后休闲"
    polluted["reviews"][0]["evidence_summary"] = "缺少运动后休闲场景"
    runtime, llm, entries = _runtime([polluted, _review()])
    diagnostics = []
    state = {
        "request": "分别用于室内训练和运动后休闲",
        "candidate_scenario_assignments": ["室内训练"],
        "requested_scenarios": ["室内训练", "运动后休闲"],
    }

    reviews = BatchOutfitReviewer(runtime, diagnostics).review(state, entries, None)

    assert reviews[0].approved
    assert runtime.model_calls == llm.call_count == 2
    assert diagnostics[-1]["protocol_repair"] == "completed"
    assert "不得因未覆盖其他场景" in llm.calls[1]["user"]


def test_exhausted_protocol_repair_is_not_quality_rejection():
    invalid = _review()
    invalid["reviews"][0]["intent_checks"] *= 2
    runtime, _, entries = _runtime([deepcopy(invalid), deepcopy(invalid)])
    reviews = BatchOutfitReviewer(runtime).review({"request": "日常搭配"}, entries, None)
    assert not reviews[0].approved
    assert runtime.model_calls == 2
    assert entries[0]["_review_assessment"]["next_action"] == "repair_review"
    assert entries[0]["_review_assessment"]["quality_status"] == "unreviewed"


def test_repair_budget_preserves_candidates_without_extra_call():
    invalid = _review()
    invalid["reviews"][0]["intent_checks"] = []
    runtime, _, entries = _runtime([invalid], max_model_calls=1)
    diagnostics = []
    reviews = BatchOutfitReviewer(runtime, diagnostics).review({"request": "日常搭配"}, entries, None)
    assert not reviews[0].approved and runtime.model_calls == 1
    assert diagnostics[-1]["protocol_repair"] == "budget_skipped"


@pytest.mark.parametrize("status,action", [("unknown", "gather_evidence"), ("contradicted", "revise")])
def test_constraint_result_does_not_rewrite_model_scores(status, action):
    payload = _review(9)
    payload["reviews"][0]["intent_checks"][0][1] = status
    runtime, _, entries = _runtime([payload])
    reviews = BatchOutfitReviewer(runtime).review({"request": "日常搭配"}, entries, None)
    assert not reviews[0].approved and reviews[0].dimension_scores.request_relevance == 9
    assert entries[0]["_review_assessment"]["next_action"] == action
    assert runtime.model_calls == 1


def test_frozen_catalog_evidence_overrides_critic_unknown_without_rescoring():
    environment = Environment(None, [
        make_item("dress", "dress", "Blue dress", "blue"),
        make_item(
            "shoe", "shoes", "Leather Oxford", "black",
            description="Lace-up construction with a cushioned insole.",
        ),
    ], EnvironmentFacts())
    payload = _review(8)
    payload["reviews"][0]["intent_checks"] = [
        [0, "supported", [1, 2], "整体符合城市旅行请求"],
        [1, "unknown", [2], "未识别到步行性能证据"],
    ]
    llm = FakeLlm([payload])
    harness = StyleForgeHarness(llm=llm, environment=environment)
    entries = [{
        "item_ids": ["dress", "shoe"],
        "outfit": environment.snapshot_outfit("look", ["dress", "shoe"]),
    }]
    diagnostics = []
    state = {
        "request": "城市旅行，需要适合长时间步行",
        "semantic_fit_goals": [{
            "slot": "footwear",
            "source_text": "适合长时间步行",
            "goal": "鞋履具有可验证的缓震或支撑",
            "priority": "required",
            "evidence_basis": "product_verification",
            "verification_terms": ["cushioned", "support"],
        }],
    }

    reviews = BatchOutfitReviewer(harness.runtime, diagnostics).review(state, entries, None)

    assert reviews[0].approved
    assert reviews[0].dimension_scores.request_relevance == 8
    checks = diagnostics[0]["reviews"][0]["intent_checks"]
    assert checks[1]["status"] == "supported"
    assert checks[1]["item_ids"] == ["shoe"]
    fact = diagnostics[0]["reviews"][0]["fact_check"]
    assert fact["objective_overrides"][0]["reported_status"] == "unknown"
    assert fact["objective_overrides"][0]["frozen_status"] == "supported"
    assert "冻结商品证据矩阵" in llm.calls[0]["user"]


def test_freshness_is_ranking_dimension_not_generic_veto():
    payload = _review()
    payload["reviews"][0]["dimension_scores"][-1] = 5
    runtime, _, entries = _runtime([payload])
    reviews = BatchOutfitReviewer(runtime).review({"request": "日常搭配"}, entries, None)
    assert reviews[0].approved and reviews[0].dimension_scores.freshness == 5


def test_single_critic_repairs_only_its_own_protocol():
    runtime, _, entries = _runtime([{"wrong": True}, _review()])
    outcome = make_critic_node(runtime)({"request": "日常搭配", "working_draft": Draft(entries[0]["outfit"])})
    assert outcome["critic_result"].approved and runtime.model_calls == 2
    assert len(outcome["critic_diagnostics"]) == 2


def test_optional_revision_reserves_generation_and_review_time():
    runtime, _, _ = _runtime([], max_elapsed_seconds=12, max_model_calls=10)
    runtime.started_at = perf_counter() - 5
    assert not runtime.can_afford_calls(2)
    assert runtime.can_afford_calls(1)


def test_optional_small_revision_scales_observed_full_slate_time():
    runtime, _, _ = _runtime([], max_elapsed_seconds=12, max_model_calls=10)
    runtime.started_at = perf_counter() - 5
    assert runtime.can_afford_calls(2, call_scales=(0.4, 0.4))


def test_tool_context_cannot_overwrite_router_intent():
    spec = TaskSpec(request="蓝裙搭配", task_type="item_advice", goal="围绕蓝裙造型")
    context = ToolContext(spec.state_fields())
    assert intent_update(context, UserIntent(message="新要求", goal="新增包包"))["user_intent"] == spec.intent()


def test_critic_protocol_checks_and_prompt_share_authoritative_snapshot():
    spec = TaskSpec(request="搭配鞋子", task_type="outfit_recommend", goal="搭配", required_slots=("footwear",))
    state = {**spec.state_fields(), "semantic_required_slots": ["outerwear"], "request": "失效旧请求"}
    runtime, llm, entries = _runtime([_review()])
    reviews = BatchOutfitReviewer(runtime).review(state, entries, None)
    assert reviews[0].approved and runtime.model_calls == 1
    assert "requirement_index=0：搭配鞋子" in llm.calls[0]["user"]
    assert "失效旧请求" not in llm.calls[0]["user"]


def test_harness_freezes_raw_preferences_but_resolves_each_agent_view():
    class Retriever:
        calls = 0

        def retrieve(self, agent, state):
            self.calls += 1
            return [{"agent": agent, "content": state["raw_preferences"][0]["content"]}]

    harness = StyleForgeHarness(llm=FakeLlm([]), environment=Environment(None, [], EnvironmentFacts()))
    retriever = Retriever()
    harness.runtime.assembler.memory_retriever = retriever
    source = [{"content": "不喜欢高跟鞋"}]
    prepared = harness._prepare_state({"request": "日常搭配", "raw_preferences": source})
    source[0]["content"] = "之后发生变化的偏好"
    for agent in ("stylist", "stylist_batch", "critic", "critic_batch", "extension"):
        context = harness.runtime.assembler.assemble(agent, prepared)
        assert context.memories == [{"agent": agent, "content": "不喜欢高跟鞋"}]
    assert retriever.calls == 5


@pytest.mark.parametrize("fields", [
    {"required_slots": ["invented"]},
    {"slot_choices": [{"source_text": "鞋或包", "slots": ["footwear"]}]},
    {"item_constraints": [{"slot": "footwear", "source_text": "蓝鞋", "include_any": [""], "exclude_any": []}]},
])
def test_snapshot_deserialization_keeps_semantic_validation(fields):
    with pytest.raises(ValidationError):
        TaskSpec(request="蓝鞋", task_type="outfit_recommend", goal="搭配", **fields)


@pytest.mark.parametrize("failure", ["none", "transport", "partial"])
def test_protocol_repair_commits_one_complete_score_cohort(failure):
    first = _review(8)
    invalid = deepcopy(first["reviews"][0])
    invalid["candidate_index"] = 2
    invalid["intent_checks"] *= 2
    first["reviews"].append(invalid)
    first["preference_order"] = [1, 2]
    repaired = _review(3)
    second = deepcopy(repaired["reviews"][0])
    second.update(candidate_index=2, dimension_scores=[9] * 5)
    repaired["reviews"].append(second)
    repaired["preference_order"] = [2, 1]
    if failure == "partial":
        repaired["reviews"][0]["intent_checks"] *= 2
    runtime, _, entries = _runtime([first, LlmUnavailable("timeout") if failure == "transport" else repaired])
    entries.append(deepcopy(entries[0]))
    diagnostics = []
    reviews = BatchOutfitReviewer(runtime, diagnostics).review({"request": "日常搭配"}, entries, None)
    assert entries[0]["_review_fact_status"] == "verified"
    if failure == "none":
        assert reviews[0].approved and reviews[0].dimension_scores.request_relevance == 3
        assert entries[1]["_review_fact_status"] == "verified"
        assert reviews[1].dimension_scores.request_relevance == 9
        assert {entry["_critic_review_cohort"] for entry in entries} == {2}
        assert [entry["_critic_preference_rank"] for entry in entries] == [2, 1]
    else:
        assert reviews[0].approved and reviews[0].dimension_scores.request_relevance == 8
        assert entries[1]["_review_fact_status"] == "invalid"
        assert reviews[1].dimension_scores.request_relevance == 5
        assert {entry["_critic_review_cohort"] for entry in entries} == {1}
        assert diagnostics[-1]["protocol_repair"] == "failed_preserved_original"
        assert diagnostics[-1]["effective_reviews"][0]["dimension_scores"]["request_relevance"] == 8
    assert runtime.model_calls == 2


def test_fallback_explains_tradeoff_without_internal_critic_vocabulary():
    from styleforge.workflow.task_workflow import MultiTaskWorkflow
    candidate = {"status": "DEGRADED_ACCEPTED",
                 "review": {"approved": False, "issues": ["批准结论与核心质量维度不一致"]},
                 "_review_evidence_summary": "白衬衫配黑长裤；但鞋子与整体配色略冲突。"}
    text = MultiTaskWorkflow._candidate_degraded_reason(candidate)
    assert "批准结论" not in text and "配色略冲突" in text


def test_revision_directive_does_not_describe_delivered_shoes():
    from styleforge.workflow.task_workflow import MultiTaskWorkflow

    _, _, entries = _runtime([])
    entry = entries[0]
    entry.update(status="DEGRADED_ACCEPTED", review={
        "approved": False, "feedback": "仅将雨靴换为有缓震支撑证据的步行通勤鞋，其余保留。",
        "issues": ["雨靴无缓震支撑证据"],
    })
    for issues in (["雨靴无缓震支撑证据"], []):
        entry["review"]["issues"] = issues
        reason = MultiTaskWorkflow._candidate_degraded_reason(entry)
        details = " ".join(MultiTaskWorkflow._harness_recommend_reasons(entry, None))
        assert reason and "换为" not in reason + details
        if issues:
            assert issues[0] in reason and issues[0] in details


def test_rejected_output_replaces_unsupported_generator_claims():
    from styleforge.workflow.task_workflow import MultiTaskWorkflow

    _, _, entries = _runtime([])
    entry = entries[0]
    entry["outfit"] = entry["outfit"].model_copy(update={"reasoning": "保证长时间走路舒适"})
    entry["review"] = {"approved": False, "feedback": "舒适性缺少商品信息证据"}
    entry["_review_evidence_summary"] = "保证长时间走路舒适"
    reasons = MultiTaskWorkflow._harness_recommend_reasons(entry, None)
    assert "保证长时间走路舒适" not in " ".join(reasons)
    assert "舒适性缺少商品信息证据" in " ".join(reasons)


def test_component_comfort_fact_does_not_become_standing_guarantee():
    from styleforge.workflow.task_workflow import MultiTaskWorkflow

    environment = Environment(None, [
        make_item("top", "top", "White Shirt"),
        make_item("bottom", "pants", "Black Trousers"),
        make_item(
            "shoe", "shoes", "Suede Loafers",
            description="Lightly padded insole. Stacked heel.",
        ),
    ], EnvironmentFacts())
    entry = {
        "outfit": environment.snapshot_outfit("look", ["top", "bottom", "shoe"]),
        "review": {"approved": True},
        "_review_evidence_summary": (
            "白衬衫和西裤专业；乐福鞋有轻垫鞋垫支撑久站；裙装久站无碍；"
            "专业感与久站基础证据成立，协调性受颜色未知限制"
        ),
    }

    reasons = MultiTaskWorkflow._harness_recommend_reasons(entry, None)
    text = " ".join(reasons)

    assert "支撑久站" not in text
    assert "久站无碍" not in text
    assert "久站基础证据成立" not in text
    assert "商品描述包含轻垫鞋垫" in text
    assert "连续久站适配性仍需实际试穿" in text


@pytest.mark.parametrize("revision_score", [4, 6, 8])
def test_item_revision_compares_same_cohort_and_retains_original_on_tie(revision_score):
    from styleforge.agentic.agents.extension.graph import _review_with_revision
    from tests.test_item_advice_review import _revision_patch, _revision_setup, _reviews

    runtime, llm, state, agent1, shipped = _revision_setup([
        _reviews(), _revision_patch(reasoning="新候选"),
        _reviews((6, revision_score), (2, 1)),
    ])
    result = _review_with_revision(runtime, state, agent1, shipped)["extension_result"]["result"]
    ids = {row["outfit_id"] for row in result["sample_outfits"]}
    assert {"look-2", "look-3"} <= ids
    assert ("item-revision-1" in ids) == (revision_score > 6)
    assert ("look-1" in ids) == (revision_score <= 6)
    assert result["quality_revision"]["compared_count"] == 2
    assert runtime.model_calls == llm.call_count == 3


@pytest.mark.parametrize("status", ["unknown", "contradicted"])
def test_high_scoring_revision_with_unmet_constraints_does_not_replace_original(status):
    from styleforge.agentic.agents.extension.graph import _review_with_revision
    from tests.test_item_advice_review import _revision_patch, _revision_setup, _reviews

    comparison = _reviews((6, 9), (2, 1))
    comparison["reviews"][1]["intent_checks"][0]["status"] = status
    runtime, llm, state, agent1, shipped = _revision_setup([
        _reviews(), _revision_patch(reasoning="新方案"), comparison,
    ])
    result = _review_with_revision(runtime, state, agent1, shipped)["extension_result"]["result"]
    assert {row["outfit_id"] for row in result["sample_outfits"]} == {"look-1", "look-2", "look-3"}
    assert result["quality_revision"]["selected_revision_count"] == 0
    assert llm.call_count == 3


@pytest.mark.parametrize("failure", [False, True])
def test_batch_failed_or_tied_comparison_keeps_original_pool(failure):
    from styleforge.agentic.batch_recommendation import BatchRecommendationRunner
    from tests.test_agentic_batch_recommendation import FakeLlm as BatchLlm, _environment, _reviews, _state, _tool

    environment = _environment()
    original_sets = [[f"top-{index}", f"bottom-{index}", f"shoe-{index}"] for index in range(1, 4)]
    llm = BatchLlm([
        ({"control": "CONTINUE"}, [_tool(ids) for ids in original_sets]), _reviews(True, True, False),
        ({"control": "CONTINUE"}, [_tool(["top-3", "bottom-2", "shoe-1"])]),
        LlmUnavailable("comparison timeout") if failure else _reviews(True, True, False, False),
    ])
    harness = StyleForgeHarness(llm=llm, environment=environment)
    outcome = BatchRecommendationRunner(harness.runtime, environment).invoke(_state(), target_candidates=3)
    assert {tuple(sorted(entry["item_ids"])) for entry in outcome["candidates"]} == {
        tuple(sorted(ids)) for ids in original_sets}
    assert harness.model_calls == 4
    if failure:
        assert outcome["batch_round_diagnostics"][1]["status"] == "comparison_failed_preserved_original"
    else:
        assert outcome["batch_round_diagnostics"][1]["comparison"]["selected_revision_count"] == 0


def test_unknown_evidence_does_not_trigger_new_outfit_generation():
    from tests.test_agentic_batch_recommendation import FakeLlm as BatchLlm, _environment, _reviews, _state, _tool

    payload = _reviews(True, True, True)
    for index, review in enumerate(payload["reviews"], 1):
        review["intent_checks"] = [{"requirement_index": 0, "status": "unknown",
                                    "item_ids": [f"top-{index}"], "evidence": "尚无充分证据"}]
    llm = BatchLlm([
        ({"control": "CONTINUE"}, [_tool([f"top-{i}", f"bottom-{i}", f"shoe-{i}"]) for i in range(1, 4)]),
        payload,
    ])
    harness = StyleForgeHarness(llm=llm, environment=_environment())
    outcome = harness.invoke_batch_recommend(_state(), target_candidates=3)
    assert outcome["batch_rounds"] == 1
    assert sum("tools" in call for call in llm.calls) == 1
    assert len(outcome["candidates"]) == 3
