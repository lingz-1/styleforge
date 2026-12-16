from __future__ import annotations

from pathlib import Path

import pytest

from styleforge.agentic.agents.extension.item_review import review_item_advice
from styleforge.agentic.environment import Environment
from styleforge.agentic.harness import StyleForgeHarness
from styleforge.agentic.runtime.agent_runtime import AgentBudgetExceeded
from styleforge.llm.client import LlmUnavailable
from styleforge.models.agent_tasks import Agent1TaskOutput
from styleforge.models.agentic_contract import EnvironmentFacts, UserIntent
from styleforge.orchestration.task_router import TaskType
from styleforge.tools.extension_items import item_summary
from tests.helpers import make_item
from tests.llm.fake_llm import FakeLlm


def _setup(script):
    items = [make_item("anchor", "dress", "Navy midi dress", "navy"),
             *[make_item(f"shoe-{i}", "shoes", f"Low heel shoe {i}", "black") for i in range(1, 4)]]
    environment = Environment(connection=None, wardrobe_items=items, facts=EnvironmentFacts())
    llm = FakeLlm(script)
    harness = StyleForgeHarness(
        llm=llm, environment=environment,
        instructions_root=Path("apps/api/styleforge/agentic/instructions"),
    )
    anchor = item_summary(items[0])
    groups = {"footwear": [item_summary(item) for item in items[1:]]}
    agent1 = Agent1TaskOutput(task_type=TaskType.ITEM_ADVICE, intent_summary="单品造型",
                             facts={"anchor_item": anchor, "compatible_items_by_slot": groups})
    state = {"request": "围绕这条裙子搭配鞋子", "semantic_required_slots": ["footwear"]}
    intent = UserIntent(message=state["request"], goal="围绕锚点造型", requirements=["保留裙子"])
    shipped = {"user_intent": intent, "extension_result": {
        "task_type": "item_advice", "status": "completed", "summary": "单品造型",
        "result": {"status": "completed", "title": "搭配", "summary": "三套候选",
                   "anchor_item": anchor, "anchor_source": "wardrobe", "compatible_items_by_slot": groups,
                   "sample_outfits": [{"outfit_id": f"look-{i}", "item_ids": ["anchor", f"shoe-{i}"],
                                       "reasoning": "生成器未审校的说明", "score": 100,
                                       "review_status": "approved"} for i in range(1, 4)]}}}
    return harness.runtime, llm, state, agent1, shipped


def _reviews(scores=(6, 9, 8), order=(2, 3, 1)):
    keys = ("request_relevance", "request_specificity", "outfit_coordination", "wearability", "freshness")
    return {"reviews": [{"candidate_index": i, "approved": score >= 7, "issues": [],
                         "feedback": "适配依据", "evidence_summary": f"方案{i}的真实款式依据",
                         "fact_check": {"item_indices": [1, 2], "missing_required_slots": []},
                         "intent_checks": [{"requirement_index": j, "status": "supported",
                                            "item_indices": [1, 2], "evidence": "保留真实裙子并选择鞋履"}
                                           for j in range(1)],
                         "dimension_scores": dict.fromkeys(keys, score)}
                        for i, score in enumerate(scores, 1)], "preference_order": list(order)}


def test_review_does_not_publish_conflicting_colors_or_rewrite_details():
    payload = _reviews()
    for row in payload["reviews"]:
        row.update(evidence_summary="连衣裙与白鞋，黑色鞋带呼应。", feedback="白色运动鞋配白包。")
    runtime, _, state, agent1, shipped = _setup([payload])
    result = review_item_advice(runtime, state, agent1, shipped)["extension_result"]["result"]
    for row in result["sample_outfits"]:
        assert "白鞋" not in row["reasoning"]
        assert "黑色鞋带" in row["review_evidence"]
        assert "白色运动鞋" not in row["review_feedback"]


def test_item_review_scores_and_sorts_without_generator_claims():
    runtime, llm, state, agent1, shipped = _setup([_reviews()])
    result = review_item_advice(runtime, state, agent1, shipped)["extension_result"]["result"]
    assert result["review_status"] == "completed"
    assert [row["outfit_id"] for row in result["sample_outfits"]] == ["look-2", "look-3", "look-1"]
    assert [row["score"] for row in result["sample_outfits"]] == [90, 80, 60]
    assert [row["review_status"] for row in result["sample_outfits"]] == ["approved", "approved", "rejected"]
    assert all("anchor" in row["item_ids"] for row in result["sample_outfits"])
    assert llm.call_count == 1
    assert "生成器未审校的说明" not in llm.calls[0]["user"]
    assert "requirement_index=0：围绕这条裙子搭配鞋子" in llm.calls[0]["user"]


def test_item_review_tie_uses_preference_order():
    args = _setup([_reviews((8, 8, 8), (3, 1, 2))])
    runtime, _, state, agent1, shipped = args
    result = review_item_advice(runtime, state, agent1, shipped)["extension_result"]["result"]
    assert [row["outfit_id"] for row in result["sample_outfits"]] == ["look-3", "look-1", "look-2"]


def test_item_competition_reviews_six_once_but_returns_best_three():
    payload = _reviews((5, 6, 6, 9, 8, 8), (4, 6, 5, 2, 3, 1))
    runtime, llm, state, agent1, shipped = _setup([payload])
    groups = agent1.facts["compatible_items_by_slot"]["footwear"]
    for i in range(4, 7):
        groups.append(item_summary(make_item(f"shoe-{i}", "shoes", f"Low heel shoe {i}", "black")))
        shipped["extension_result"]["result"]["sample_outfits"].append({
            "outfit_id": f"look-{i}", "item_ids": ["anchor", f"shoe-{i}"], "reasoning": "另一真实候选",
        })
    result = review_item_advice(runtime, state, agent1, shipped)["extension_result"]["result"]
    assert [row["outfit_id"] for row in result["sample_outfits"]] == ["look-4", "look-6", "look-5"]
    assert result["candidate_selection"]["reviewed_pool_count"] == 6
    assert result["candidate_selection"]["candidate_pool_count"] == 6
    assert result["candidate_selection"]["approved_returned_count"] == 3
    assert not result["limitations"]
    assert [card["item_id"] for card in result["compatible_items_by_slot"]["footwear"]] == [
        "shoe-4", "shoe-5", "shoe-6",
    ]
    assert llm.call_count == 1 and "候选6：" in llm.calls[0]["user"]


def test_item_competition_respects_explicit_output_limit():
    runtime, _, state, agent1, shipped = _setup([_reviews()])
    agent1.facts["output_target_count"] = 1
    result = review_item_advice(runtime, state, agent1, shipped)["extension_result"]["result"]
    assert len(result["sample_outfits"]) == 1 and result["sample_outfits"][0]["outfit_id"] == "look-2"


def test_item_selection_prefers_distinct_core_outfits_over_accessory_only_variant():
    runtime, _, state, agent1, shipped = _setup([_reviews((9, 8, 7, 8), (1, 2, 4, 3))])
    shorts = item_summary(make_item("shorts", "shorts", "Training shorts", "black"))
    jeans = item_summary(make_item("jeans", "jeans", "Straight jeans", "blue"))
    cap = item_summary(make_item("cap", "hats", "Sport cap", "black"))
    agent1.facts["compatible_items_by_slot"].update({
        "bottom": [shorts, jeans],
        "accessory": [cap],
    })
    agent1.facts["requested_scenarios"] = ["室内训练", "户外慢跑", "运动后休闲"]
    groups = shipped["extension_result"]["result"]["compatible_items_by_slot"]
    groups.update({"bottom": [shorts, jeans], "accessory": [cap]})
    shipped["extension_result"]["result"]["sample_outfits"] = [
        {"outfit_id": "training", "item_ids": ["anchor", "shorts", "shoe-1"],
         "reasoning": "室内训练"},
        {"outfit_id": "running", "item_ids": ["anchor", "shorts", "shoe-2"],
         "reasoning": "户外慢跑"},
        {"outfit_id": "accessory-variant", "item_ids": ["anchor", "shorts", "shoe-1", "cap"],
         "reasoning": "运动后休闲"},
        {"outfit_id": "leisure", "item_ids": ["anchor", "jeans", "shoe-1"],
         "reasoning": "运动后休闲"},
    ]

    result = review_item_advice(runtime, state, agent1, shipped)["extension_result"]["result"]

    assert [row["outfit_id"] for row in result["sample_outfits"]] == [
        "training", "running", "leisure",
    ]
    assert result["candidate_selection"]["returned_core_signature_count"] == 3
    assert result["candidate_selection"]["approved_returned_count"] == 3


def test_multi_scenario_hard_diversity_precedes_approved_near_duplicate():
    runtime, _, state, agent1, shipped = _setup([_reviews((9, 8, 8, 6), (1, 2, 3, 4))])
    shorts = item_summary(make_item("shorts", "shorts", "Training shorts", "black"))
    jeans = item_summary(make_item("jeans", "jeans", "Straight jeans", "blue"))
    cap = item_summary(make_item("cap", "hats", "Sport cap", "black"))
    agent1.facts["compatible_items_by_slot"].update({
        "bottom": [shorts, jeans], "accessory": [cap],
    })
    agent1.facts["requested_scenarios"] = ["室内训练", "户外慢跑", "运动后休闲"]
    shipped["extension_result"]["result"]["compatible_items_by_slot"].update({
        "bottom": [shorts, jeans], "accessory": [cap],
    })
    shipped["extension_result"]["result"]["sample_outfits"] = [
        {"outfit_id": "training", "item_ids": ["anchor", "shorts", "shoe-1"],
         "reasoning": "室内训练"},
        {"outfit_id": "running", "item_ids": ["anchor", "shorts", "shoe-2"],
         "reasoning": "户外慢跑"},
        {"outfit_id": "approved-near-duplicate", "item_ids": ["anchor", "shorts", "shoe-1", "cap"],
         "reasoning": "运动后休闲"},
        {"outfit_id": "distinct-leisure", "item_ids": ["anchor", "jeans", "shoe-1"],
         "reasoning": "运动后休闲"},
    ]

    result = review_item_advice(runtime, state, agent1, shipped)["extension_result"]["result"]

    assert [row["outfit_id"] for row in result["sample_outfits"]] == [
        "training", "running", "distinct-leisure",
    ]
    assert result["candidate_selection"]["returned_core_signature_count"] == 3
    assert result["candidate_selection"]["approved_returned_count"] == 2
    assert result["sample_outfits"][-1]["review_status"] == "rejected"


def test_item_revision_core_signature_ignores_accessory_only_difference():
    from styleforge.agentic.agents.extension.graph import _item_advice_core_signature

    cards = {
        "anchor": {"item_type": "top"},
        "shorts": {"item_type": "shorts"},
        "shoe": {"item_type": "shoes"},
        "cap": {"item_type": "hats"},
    }

    assert _item_advice_core_signature(
        ["anchor", "shorts", "shoe"], cards, "anchor",
    ) == _item_advice_core_signature(
        ["anchor", "shorts", "shoe", "cap"], cards, "anchor",
    )


@pytest.mark.parametrize("defect", ["outside_id", "missing_requirement", "empty_support"])
def test_item_review_invalid_evidence_is_unscored_not_approved(defect):
    payload = _reviews((9, 9, 9))
    review = payload["reviews"][0]
    if defect == "outside_id":
        review["intent_checks"][0] = {"requirement_index": 0, "status": "supported",
                                       "item_ids": ["shoe-2"], "evidence": "错误引用别套的鞋子"}
    elif defect == "missing_requirement":
        review["intent_checks"].pop()
    elif defect == "empty_support":
        review["intent_checks"][0]["item_indices"] = []
    runtime, _, state, agent1, shipped = _setup([payload])
    runtime.max_model_calls = 1
    result = review_item_advice(runtime, state, agent1, shipped)["extension_result"]["result"]
    unreviewed = next(row for row in result["sample_outfits"] if row["outfit_id"] == "look-1")
    assert result["review_status"] == "partial"
    assert unreviewed["score"] is None and unreviewed["review_status"] == "unreviewed"


@pytest.mark.parametrize("error", [LlmUnavailable("timeout"), AgentBudgetExceeded("budget exhausted"),
                                  {"reviews": [], "preference_order": []}, {"bad": True}])
def test_item_review_failure_keeps_real_candidates_without_fake_scores(error):
    runtime, _, state, agent1, shipped = _setup([error])
    runtime.max_model_calls = 1
    result = review_item_advice(runtime, state, agent1, shipped)["extension_result"]["result"]
    assert result["review_status"] == "unavailable"
    assert result["candidate_selection"]["reviewed_pool_count"] == 0
    assert result["candidate_selection"]["candidate_pool_count"] == 3
    assert all(row["score"] is None and row["review_status"] == "unreviewed" for row in result["sample_outfits"])
    assert [row["outfit_id"] for row in result["sample_outfits"]] == ["look-1", "look-2", "look-3"]
    assert result["limitations"]


@pytest.mark.parametrize("status", ["contradicted", "unknown"])
def test_item_review_uncertain_intent_cannot_be_approved(status):
    payload = _reviews((9, 9, 9))
    payload["reviews"][0]["intent_checks"][0]["status"] = status
    runtime, _, state, agent1, shipped = _setup([payload])
    result = review_item_advice(runtime, state, agent1, shipped)["extension_result"]["result"]
    rejected = next(row for row in result["sample_outfits"] if row["outfit_id"] == "look-1")
    assert rejected["review_status"] == "rejected"
    assert rejected["dimension_scores"]["request_relevance"] == 9
    assert rejected["review_assessment"]["constraint_status"] == ("unknown" if status == "unknown" else "violated")


def test_item_review_does_not_call_model_for_clarification():
    runtime, llm, state, agent1, shipped = _setup([])
    shipped["extension_result"]["status"] = "needs_clarification"
    assert review_item_advice(runtime, state, agent1, shipped) is shipped
    assert not llm.calls


def _revision_setup(script):
    runtime, llm, state, agent1, shipped = _setup(script)
    agent1.facts["compatible_items_by_slot"]["footwear"].append(
        item_summary(make_item("shoe-4", "shoes", "New low heel shoe", "black"))
    )
    agent1.facts["requested_support_slots"] = ["footwear"]
    agent1.facts["anchor_source"] = "wardrobe"
    agent1.candidate_item_ids = ["anchor", "shoe-1", "shoe-2", "shoe-3", "shoe-4"]
    return runtime, llm, state, agent1, shipped


def _revision_patch(
    add_item_id="shoe-4", *, remove_item_id="shoe-1", source_candidate_index=1, reasoning="改进",
):
    return {"revisions": [{
        "source_candidate_index": source_candidate_index,
        "remove_item_id": remove_item_id,
        "add_item_id": add_item_id,
        "reasoning": reasoning,
    }]}


def test_item_revision_keeps_approved_and_compares_old_and_new_together():
    from styleforge.agentic.agents.extension.graph import _review_with_revision

    runtime, llm, state, agent1, shipped = _revision_setup([
        _reviews(), _revision_patch(reasoning="改用新鞋"),
        _reviews((6, 8), (2, 1)),
    ])
    result = _review_with_revision(runtime, state, agent1, shipped)["extension_result"]["result"]
    assert [row["outfit_id"] for row in result["sample_outfits"]] == ["look-2", "look-3", "item-revision-1"]
    assert result["candidate_selection"]["candidate_pool_count"] == 4
    assert result["candidate_selection"]["approved_returned_count"] == 3
    assert result["quality_revision"]["verified_count"] == 1
    assert llm.call_count == 3 and runtime.model_calls == 3
    assert "生成器未审校的说明" not in llm.calls[0]["user"]
    assert "候选1：anchor,shoe-1" in llm.calls[2]["user"]
    assert "候选2：anchor,shoe-4" in llm.calls[2]["user"]
    assert "候选3：" not in llm.calls[2]["user"]
    assert result["quality_revision"]["selected_revision_count"] == 1
    assert "固定锚点" in llm.calls[2]["user"]
    schema = llm.calls[1]["json_schema"]
    assert schema["properties"]["revisions"]["maxItems"] == 1
    patch = schema["$defs"]["_ItemRevisionPatch"]["properties"]
    assert patch["source_candidate_index"]["enum"] == [1]
    assert patch["add_item_id"]["enum"] == ["shoe-4"]


def test_item_revision_budget_reserves_both_generation_and_review():
    from styleforge.agentic.agents.extension.graph import _review_with_revision

    runtime, llm, state, agent1, shipped = _revision_setup([_reviews()])
    runtime.max_model_calls = 2
    result = _review_with_revision(runtime, state, agent1, shipped)["extension_result"]["result"]
    assert result["quality_revision"]["status"] == "budget_skipped"
    assert llm.call_count == 1 and result["sample_outfits"][2]["score"] == 60


def test_visible_fit_evidence_gap_can_replace_support_item_once():
    from styleforge.agentic.agents.extension.graph import _review_with_revision

    initial = _reviews((8, 8, 8))
    for review in initial["reviews"]:
        review["approved"] = False
        review["intent_checks"][0]["status"] = "unknown"
        review["feedback"] = "当前鞋履没有足够的可见适配证据，请选择有明确依据的备选"
    runtime, llm, state, agent1, shipped = _revision_setup([
        initial,
        _revision_patch(reasoning="改用证据明确的鞋履"),
        _reviews((6, 6, 6, 8), (4, 1, 2, 3)),
    ])
    state["semantic_fit_goals"] = [{
        "slot": "footwear", "source_text": "鞋履需要适合本次活动", "goal": "活动适配",
        "priority": "required", "evidence_basis": "visible_assessment",
    }]
    result = _review_with_revision(runtime, state, agent1, shipped)["extension_result"]["result"]
    assert result["quality_revision"]["status"] == "reviewed", result["quality_revision"]
    assert result["quality_revision"]["selected_revision_count"] == 1
    assert "item-revision-1" in [row["outfit_id"] for row in result["sample_outfits"]]
    assert llm.call_count == 3


def test_two_missing_looks_get_one_extra_patch_for_same_cohort_selection():
    from styleforge.agentic.agents.extension.graph import _review_with_revision

    runtime, llm, state, agent1, shipped = _revision_setup([])
    for index in (5, 6):
        card = item_summary(make_item(f"shoe-{index}", "shoes", f"Alternative shoe {index}", "brown"))
        agent1.facts["compatible_items_by_slot"]["footwear"].append(card)
        agent1.candidate_item_ids.append(card["item_id"])
    llm.script = [
        _reviews((8, 6, 6), (1, 2, 3)),
        {"revisions": [
            {"source_candidate_index": 1, "remove_item_id": "shoe-2", "add_item_id": "shoe-4",
             "reasoning": "替换第二套鞋履"},
            {"source_candidate_index": 1, "remove_item_id": "shoe-2", "add_item_id": "shoe-5",
             "reasoning": "第二套的另一鞋履方向"},
            {"source_candidate_index": 2, "remove_item_id": "shoe-3", "add_item_id": "shoe-6",
             "reasoning": "替换第三套鞋履"},
        ]},
        _reviews((6, 6, 8, 7, 8), (3, 5, 4, 1, 2)),
    ]
    result = _review_with_revision(runtime, state, agent1, shipped)["extension_result"]["result"]
    assert result["quality_revision"]["proposed_count"] == 3
    assert result["quality_revision"]["valid_count"] == 3
    assert result["quality_revision"]["selected_revision_count"] == 2
    assert result["candidate_selection"]["candidate_pool_count"] == 6
    assert result["candidate_selection"]["approved_returned_count"] == 3
    schema = llm.calls[1]["json_schema"]
    assert schema["properties"]["revisions"]["maxItems"] == 3
    assert schema["$defs"]["_ItemRevisionPatch"]["properties"]["add_item_id"]["enum"] == [
        "shoe-4", "shoe-5", "shoe-6",
    ]


def test_hidden_product_evidence_gap_does_not_trigger_speculative_revision():
    from styleforge.agentic.agents.extension.graph import _review_with_revision

    initial = _reviews((8, 8, 8))
    for review in initial["reviews"]:
        review["approved"] = False
        review["intent_checks"][0]["status"] = "unknown"
        review["feedback"] = "商品资料不能确认隐藏性能"
    runtime, llm, state, agent1, shipped = _revision_setup([initial])
    state["semantic_fit_goals"] = [{
        "slot": "footwear", "source_text": "必须防滑", "goal": "防滑性能",
        "priority": "required", "evidence_basis": "product_verification",
    }]
    result = _review_with_revision(runtime, state, agent1, shipped)["extension_result"]["result"]
    assert result["quality_revision"]["status"] == "no_verified_feedback"
    assert llm.call_count == 1


@pytest.mark.parametrize("stage", ["generation", "review", "invalid_review"])
def test_item_revision_failure_does_not_lose_first_review(stage):
    from styleforge.agentic.agents.extension.graph import _review_with_revision

    script = [_reviews()]
    if stage == "generation":
        script.append(LlmUnavailable("revision timeout"))
    else:
        script.extend([_revision_patch(),
                       LlmUnavailable("critic timeout") if stage == "review" else _reviews((6, 9), (2, 1))])
        if stage == "invalid_review":
            script[-1]["reviews"][1]["intent_checks"] = []
    runtime, _, state, agent1, shipped = _revision_setup(script)
    if stage == "invalid_review":
        runtime.max_model_calls = 3
    result = _review_with_revision(runtime, state, agent1, shipped)["extension_result"]["result"]
    assert [row["score"] for row in result["sample_outfits"]] == [90, 80, 60]
    assert result["candidate_selection"]["candidate_pool_count"] == 3
    assert result["review_status"] == "completed"
    assert result["quality_revision"]["status"] == (
        "comparison_failed_preserved_original" if stage == "invalid_review" else "failed")


@pytest.mark.parametrize("defect", ["anchor", "outside", "duplicate", "incomplete", "score", "extra_count", "semantic"])
def test_item_revision_rejects_invalid_proposals_without_reviewing(defect):
    from styleforge.agentic.agents.extension.graph import _review_with_revision

    row = {"source_candidate_index": 1, "remove_item_id": "shoe-1",
           "add_item_id": "shoe-4", "reasoning": "改进"}
    if defect == "anchor":
        row["remove_item_id"] = "anchor"
    elif defect == "outside":
        row["add_item_id"] = "outside"
    elif defect == "duplicate":
        row["add_item_id"] = "shoe-1"
    elif defect == "incomplete":
        row["add_item_id"] = "anchor"
    elif defect == "score":
        row["score"] = 100
    payload = {"revisions": [row]}
    if defect == "extra_count":
        payload["revisions"] *= 2
    runtime, llm, state, agent1, shipped = _revision_setup([_reviews(), payload])
    if defect == "semantic":
        agent1.facts["semantic_item_constraints"] = [{
            "slot": "footwear", "include_any": ["red"], "exclude_any": [], "source_text": "红色鞋子",
        }]
    result = _review_with_revision(runtime, state, agent1, shipped)["extension_result"]["result"]
    assert llm.call_count == 2
    assert result["quality_revision"]["status"] in {"failed", "no_valid_candidates"}
    assert [row["score"] for row in result["sample_outfits"]] == [90, 80, 60]


def test_item_revision_is_not_called_without_verified_rejection():
    from styleforge.agentic.agents.extension.graph import _review_with_revision

    payload = _reviews((9, 9, 9))
    for review in payload["reviews"]:
        review["intent_checks"] = []
    runtime, llm, state, agent1, shipped = _revision_setup([payload])
    runtime.max_model_calls = 1
    result = _review_with_revision(runtime, state, agent1, shipped)["extension_result"]["result"]
    assert result["quality_revision"]["status"] == "no_verified_feedback"
    assert llm.call_count == 1


def test_item_closing_runs_bounded_generation_review_revision_review_flow():
    from styleforge.agentic.agents.extension.graph import make_extension_closing

    runtime, llm, state, agent1, shipped = _revision_setup([])
    llm.script = [
        {"status": "completed", "summary": "单品造型", "user_intent": shipped["user_intent"].model_dump(),
         "result": shipped["extension_result"]["result"]},
        _reviews(), _revision_patch(reasoning="更协调"),
        _reviews((6, 8), (2, 1)),
    ]
    outcome = make_extension_closing(runtime)({**state, "extension_facts": agent1.model_dump(mode="json")})
    result = outcome["extension_result"]["result"]
    assert result["candidate_selection"]["approved_returned_count"] == 3
    from styleforge.agentic.tools.local_tools import AGENT_CRITIC_BATCH

    assert runtime.llm_calls_by_agent == {"extension_closing": 1, AGENT_CRITIC_BATCH: 2, "item_advice_revision": 1}
    assert runtime.model_calls == llm.call_count == 4


def test_revision_respects_required_support_slot_and_does_not_silently_fill_it():
    from styleforge.agentic.agents.extension.graph import _review_with_revision

    runtime, llm, state, agent1, shipped = _revision_setup([
        _reviews(), _revision_patch(reasoning="缺配饰"),
    ])
    accessory = item_summary(make_item("necklace", "necklace", "Necklace"))
    agent1.facts["compatible_items_by_slot"]["accessory"] = [accessory]
    agent1.facts["requested_support_slots"].append("accessory")
    agent1.candidate_item_ids.append("necklace")
    result = _review_with_revision(runtime, state, agent1, shipped)["extension_result"]["result"]
    assert llm.call_count == 2
    assert result["quality_revision"]["status"] == "no_valid_candidates"
    assert "用户点名槽位 accessory" in result["quality_revision"]["invalid_candidates"][0]["issues"][0]


def test_worse_revision_cannot_replace_better_scored_original():
    from styleforge.agentic.agents.extension.graph import _review_with_revision

    runtime, llm, state, agent1, shipped = _revision_setup([
        _reviews(), _revision_patch(reasoning="另一个方向"),
        _reviews((6, 4), (1, 2)),
    ])
    result = _review_with_revision(runtime, state, agent1, shipped)["extension_result"]["result"]
    assert [row["score"] for row in result["sample_outfits"]] == [90, 80, 60]
    assert result["quality_revision"]["verified_count"] == 1 and llm.call_count == 3
    assert result["candidate_selection"]["reviewed_pool_count"] == 4


def test_approved_item_slate_does_not_add_revision_calls():
    from styleforge.agentic.agents.extension.graph import _review_with_revision

    runtime, llm, state, agent1, shipped = _revision_setup([_reviews((8, 8, 8))])
    result = _review_with_revision(runtime, state, agent1, shipped)["extension_result"]["result"]
    assert result["quality_revision"]["status"] == "not_needed" and llm.call_count == 1
