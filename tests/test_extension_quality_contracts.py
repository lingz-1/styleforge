"""Generic retrieval and evidence-boundary regression tests."""

import pytest

from styleforge.agentic.agents.extension.item_review import review_item_advice
from styleforge.agentic.agents.extension.graph import (
    _clarification_draft,
    _closing_schema,
    _inflate_gap_result,
    _try_finalize,
)
from styleforge.agentic.outfit_review import review_requirements
from styleforge.llm.extension_prompts import completion_rule_for
from styleforge.llm.client import LlmInvalidJson
from styleforge.agentic.context.prompt_assembler import _format_extension_fact_body
from styleforge.models.agent_tasks import Agent1TaskOutput, Agent2TaskOutput
from styleforge.models.task import TaskExecutionInput
from styleforge.models.task_results import validate_task_result
from styleforge.orchestration.task_router import TaskRoute, TaskType
from styleforge.services.wardrobe_retrieval import WardrobeRetrievalOutcome
from styleforge.tools.extension_analysis import (
    _analyze_gap,
    _analyze_style_or_item,
    _rank_compatibility_support,
)
from styleforge.tools.extension_validation import (
    _validate_compatibility,
    _validate_gap,
    validate_extension_draft,
)
from tests.helpers import make_item


def test_item_wire_has_bounded_competition_without_changing_other_tasks():
    item = _closing_schema(TaskType.ITEM_ADVICE)["properties"]["result"]["properties"]
    compatibility = _closing_schema(TaskType.WARDROBE_COMPATIBILITY)["properties"]["result"]["properties"]
    style = _closing_schema(TaskType.STYLE_ADVICE)["properties"]["result"]["properties"]
    assert item["sample_outfits"]["maxItems"] == 6
    assert compatibility["sample_outfits"]["maxItems"] == 3
    assert style["principles"]["maxItems"] == 4
    assert style["wardrobe_matches"]["maxItems"] == 8


@pytest.mark.parametrize("wardrobe_name", ["SOLARIS Sabrina shoe in grey", "Solaris—Sabrina shoe in GREY"])
def test_compatibility_same_name_keeps_conflicting_color_sources_and_identity_unknown(wardrobe_name):
    from dataclasses import replace
    from styleforge.models.task import CandidateItem
    from styleforge.tools.extension_analysis import _analyze_compatibility

    class Knowledge:
        def search(self, *args, **kwargs):
            return [], []

    wardrobe = [make_item(f"other-{i}", "shoes", f"Generic sneaker {i}", "blue") for i in range(10)]
    wardrobe.append(replace(make_item("z-matching", "shoes", wardrobe_name, "silver"),
                            color_source="visual_inference"))
    candidate = CandidateItem(item_id="new", name="Solaris Sabrina shoe in grey", item_type="shoes", color="grey")
    route = TaskRoute(TaskType.WARDROBE_COMPATIBILITY, "wardrobe_compatibility_subgraph", 1,
                      "llm_semantic_route:compatibility", ())
    output = _analyze_compatibility(TaskExecutionInput(user_id="u", request="评估新品", candidate_item=candidate),
                                    route, wardrobe, Knowledge())
    similar = output.facts["similar_wardrobe_items"]
    assert similar[0]["item_id"] == "z-matching"
    comparison = similar[0]["comparison_evidence"]
    assert comparison["matching_basis"] == ["normalized_name_match"]
    assert comparison["product_identity_verified"] is False
    assert comparison["color_comparison"]["candidate_color"] == "grey"
    assert comparison["color_comparison"]["wardrobe_color"] == "silver"
    assert comparison["color_comparison"]["wardrobe_source"] == "visual_inference"
    assert comparison["color_comparison"]["status"] == "different_or_unknown_requires_confirmation"
    assert output.facts["candidate_item"] == candidate.model_dump(mode="json")
    assert output.facts["existing_same_slot_items"][0]["item_id"] == "z-matching"
    assert output.facts["existing_same_slot_count"] == 11
    rendered = _format_extension_fact_body(output.facts)
    assert "商品对照证据" in rendered and "visual_inference" in rendered
    assert "不证明同一 SKU" in rendered


def test_compatibility_title_only_candidate_requires_more_evidence():
    from styleforge.models.task import CandidateItem
    from styleforge.tools.extension_analysis import _analyze_compatibility

    class Knowledge:
        def search(self, *args, **kwargs):
            return [], []

    candidate = CandidateItem(
        name="通勤外套",
        item_type="unknown",
        description='{"title":"通勤外套","url_available":false}',
    )
    route = TaskRoute(
        TaskType.WARDROBE_COMPATIBILITY,
        "wardrobe_compatibility_subgraph",
        1,
        "llm_semantic_route:compatibility",
        (),
    )

    output = _analyze_compatibility(
        TaskExecutionInput(user_id="u", request="这件通勤外套值得买吗", candidate_item=candidate),
        route,
        [],
        Knowledge(),
    )

    assert output.needs_clarification is True
    assert output.constraints["candidate_evidence_incomplete"] is True
    draft = _clarification_draft(output, output.model_dump(mode="json"))
    validated = validate_task_result(TaskType.WARDROBE_COMPATIBILITY, draft["result"])
    assert validated["status"] == "needs_clarification"
    assert validated["compatibility_score"] == 0.0
    assert validated["complete_outfit_count"] == 0
    assert validated["clarification_question"]
    assert "颜色" in output.clarification_question


def test_purchase_compatibility_delivers_with_unknown_usage_scenario():
    from styleforge.models.task import CandidateItem
    from styleforge.tools.extension_analysis import _analyze_compatibility

    class Knowledge:
        def search(self, *args, **kwargs):
            return [], []

    candidate = CandidateItem(
        item_id="candidate-sequin-skirt",
        name="银色亮片半裙",
        item_type="skirt",
        color="银色",
        description="银色亮片半裙",
    )
    route = TaskRoute(
        TaskType.WARDROBE_COMPATIBILITY,
        "wardrobe_compatibility_subgraph",
        1,
        "llm_semantic_route:compatibility",
        (),
        {"scenarios": []},
    )

    first = _analyze_compatibility(
        TaskExecutionInput(
            user_id="u",
            request="这条银色亮片半裙值得加入我的衣橱吗？",
            candidate_item=candidate,
        ),
        route,
        [make_item("top", "top"), make_item("shoes", "shoes")],
        Knowledge(),
    )
    assert first.needs_clarification is False
    assert first.facts["requested_scenarios"] == []
    from styleforge.agentic.agents.extension.graph import _inflate_compatibility_result
    preview = _inflate_compatibility_result(first, status="completed", summary="", result={})
    assert preview["complete_outfit_count"] == 1
    assert set(preview["sample_outfits"][0]["wardrobe_item_ids"]) == {"top", "shoes"}
    assert preview["scenario_fit"] == "unknown"
    rejected = _inflate_compatibility_result(first, status="completed", summary="",
                                              result={"scenario_fit": "unsupported"})
    assert not rejected["sample_outfits"]

    resumed = _analyze_compatibility(
        TaskExecutionInput(
            user_id="u",
            request=(
                "这条银色亮片半裙值得加入我的衣橱吗？"
                "补充：普通办公室为主，偶尔晚餐。"
            ),
            candidate_item=candidate,
        ),
        route,
        [make_item("top", "top"), make_item("shoes", "shoes")],
        Knowledge(),
    )
    assert resumed.needs_clarification is False
    assert {"办公室", "晚餐"}.issubset(set(resumed.facts["requested_scenarios"]))


def test_style_advice_cannot_mark_grounded_approximation_infeasible():
    agent1 = Agent1TaskOutput(
        task_type=TaskType.STYLE_ADVICE,
        intent_summary="用真实衣橱近似目标风格",
        facts={"style_outfit_structurally_possible": True},
        candidate_item_ids=["top", "bottom", "shoes"],
    )
    agent2 = Agent2TaskOutput(
        task_type=TaskType.STYLE_ADVICE,
        status="infeasible",
        summary="缺少理想风格单品",
        result={
            "status": "infeasible",
            "title": "哥特风",
            "summary": "缺少理想风格单品",
        },
        used_item_ids=["top", "bottom", "shoes"],
    )

    with pytest.raises(ValueError, match="grounded approximation"):
        validate_extension_draft(
            agent1=agent1,
            agent2=agent2,
            wardrobe_ids={"top", "bottom", "shoes"},
        )


def test_conflicting_color_cannot_be_reintroduced_by_style_usage():
    from styleforge.agentic.context.prompt_assembler import _item_short
    from styleforge.tools.extension_validation import _sanitize_style_result

    hat = {"item_id": "hat", "name": "草帽", "color": "black", "color_conflict": True}
    assert "color_conflict=true" in _item_short(hat)
    assert "颜色为图像推断" in _item_short({"color": "gray", "color_source": "visual_inference"})
    agent = Agent1TaskOutput(task_type=TaskType.STYLE_ADVICE, intent_summary="风格建议",
                             candidate_item_ids=["hat"], facts={"wardrobe_matches": [hat]})
    draft = {"status": "completed", "wardrobe_matches": [{"item_id": "hat", "usage": "米色宽檐草帽"}]}
    row = _sanitize_style_result(agent, draft)["wardrobe_matches"][0]
    assert row["color"] == "black" and "米色" not in row["usage"] and "实物" in row["usage"]


def test_style_result_inflation_completes_grounded_outfit_and_recovers_status():
    from styleforge.agentic.agents.extension.graph import _inflate_style_result

    cards = [
        {"item_id": "top", "item_type": "top", "name": "Black top"},
        {"item_id": "bottom", "item_type": "pants", "name": "Gray pants"},
        {"item_id": "shoes", "item_type": "shoes", "name": "White shoes"},
    ]
    agent1 = Agent1TaskOutput(
        task_type=TaskType.STYLE_ADVICE,
        intent_summary="用真实衣橱近似美拉德",
        resolved_target={"style": "美拉德"},
        facts={
            "style_outfit_structurally_possible": True,
            "style_wardrobe_items": cards,
            "wardrobe_matches": cards,
        },
        candidate_item_ids=["top", "bottom", "shoes"],
    )

    result = _inflate_style_result(
        agent1,
        status="infeasible",
        summary="缺少理想棕色单品",
        result={
            "status": "infeasible",
            "title": "美拉德",
            "summary": "缺少理想棕色单品，可做低浓度近似。",
            "principles": [{"title": "控制色盘", "content": "使用中性色建立层次。"}],
            "wardrobe_matches": [],
            "sample_outfits": [{
                "outfit_id": "partial",
                "item_ids": ["top"],
                "reasoning": "先用深色上装压低对比。",
            }],
        },
    )

    assert result["status"] == "completed"
    assert set(result["sample_outfits"][0]["item_ids"]) == {"top", "bottom", "shoes"}
    assert {row["item_id"] for row in result["wardrobe_matches"]} == {
        "top", "bottom", "shoes"
    }


@pytest.mark.parametrize("name", ["", "shoes", "Shoes!", "Black shoes", "Shoe 1"])
def test_generic_product_name_is_not_identity_evidence(name):
    from styleforge.tools.extension_analysis import _normalized_product_name

    assert _normalized_product_name(name) == ""


def test_item_support_uses_one_semantic_batch_and_preserves_anchor_and_scope():
    wardrobe = [make_item("anchor", "dress", "Selected dress", "blue"),
                make_item("shoe", "shoes", "Relevant shoes", "black"),
                make_item("jewel", "necklace", "Relevant necklace", "silver"),
                make_item("scarf", "neckwear", "Other accessory", "black")]

    class Knowledge:
        def search(self, *args, **kwargs):
            return [], []

    class Semantic:
        calls = 0

        def search_many(self, queries, groups, **kwargs):
            self.calls += 1
            assert all(query.startswith("elegant evening outfit") for query in queries)
            assert all(item.item_id != "anchor" for group in groups for item in group)
            return [WardrobeRetrievalOutcome(
                item_ids=["outside", *[item.item_id for item in reversed(group)]],
                matched=len(group), mode="semantic", semantic_available=True,
                final_scores={"outside": 1, **{item.item_id: (.5 if item.item_id == "jewel" else .99)
                                              for item in group}},
            ) for group in groups]

    semantic = Semantic()
    route = TaskRoute(TaskType.ITEM_ADVICE, "item_advice_subgraph", 1,
                      "llm_semantic_route:item_advice", (),
                      {"retrieval_query": "elegant evening outfit",
                       "required_slots": ["one_piece", "footwear", "accessory"]})
    output = _analyze_style_or_item(
        TaskExecutionInput(user_id="u", request="搭配这条裙子", item_id="anchor"),
        route, wardrobe, Knowledge(), wardrobe_retriever=semantic,
    )
    assert semantic.calls == 1
    assert output.facts["anchor_item"]["item_id"] == "anchor"
    assert output.facts["requested_support_slots"] == ["footwear", "accessory"]
    assert output.facts["support_retrieval"]["semantic_available"]
    assert "outside" not in output.candidate_item_ids
    assert "anchor" in output.candidate_item_ids
    assert output.facts["compatible_items_by_slot"]["accessory"][0]["item_id"] == "scarf"


def test_multi_scenario_item_advice_retrieves_optional_variation_after_resume():
    wardrobe = [
        make_item("anchor", "dress", "Navy lace dress", "navy"),
        make_item("shoe-1", "shoes", "Nude pumps", "beige"),
        make_item("shoe-2", "shoes", "Black loafers", "black"),
        make_item("coat", "outwear", "Black blazer", "black"),
        make_item("bag", "bag", "Evening clutch", "black"),
        make_item("jewel", "earrings", "Pearl earrings", "white"),
    ]

    class Knowledge:
        def search(self, *args, **kwargs):
            return [], []

    class Semantic:
        def search_many(self, queries, groups, **kwargs):
            return [WardrobeRetrievalOutcome(
                item_ids=[item.item_id for item in group], matched=len(group), mode="semantic",
                semantic_available=True,
                final_scores={item.item_id: 1.0 for item in group},
            ) for group in groups]

    route = TaskRoute(
        TaskType.ITEM_ADVICE, "item_advice_subgraph", 1, "hybrid_route:session_task_resume", (),
        {
            "retrieval_query": "navy lace dress event outfits",
            "scenarios": ["婚礼", "正式晚餐", "公司活动"],
            "required_slots": ["one_piece"],
            "task_spec": {"task_type": "item_advice"},
        },
    )
    output = _analyze_style_or_item(
        TaskExecutionInput(
            user_id="u", request="继续三场合搭配", item_id="anchor", max_results=3,
        ),
        route, wardrobe, Knowledge(), wardrobe_retriever=Semantic(),
    )

    assert output.facts["requested_scenarios"] == ["婚礼", "正式晚餐", "公司活动"]
    assert output.facts["requested_support_slots"] == []
    assert {"footwear", "outerwear", "bag", "accessory"} <= set(
        output.facts["compatible_items_by_slot"]
    )
    assert output.facts["available_distinct_outfit_count"] >= 3
    assert {"shoe-1", "coat", "bag", "jewel"} <= set(output.candidate_item_ids)


def test_item_completion_rule_requires_grounded_target_and_ordered_scenes():
    output = Agent1TaskOutput(
        task_type=TaskType.ITEM_ADVICE,
        intent_summary="三场景单品造型",
        facts={
            "output_target_count": 3,
            "available_distinct_outfit_count": 6,
            "requested_scenarios": ["婚礼", "正式晚餐", "公司活动"],
        },
        candidate_item_ids=["anchor", "shoe", "coat", "bag"],
    )

    rule = completion_rule_for(output)

    assert "返回 3 套" in rule
    assert "按该顺序" in rule
    assert "单套只需满足分配给它的场景" in rule


def test_candidate_scenario_review_does_not_require_every_scene_per_outfit():
    requirements = review_requirements({
        "request": "分别适合婚礼、正式晚餐和公司活动",
        "candidate_scenario_assignments": ["婚礼", "正式晚餐", "公司活动"],
    })

    assert len(requirements) == 1
    assert "不要求单套同时满足全部场景" in requirements[0]


def test_item_review_invalid_json_degrades_without_rolling_back_task(monkeypatch):
    def invalid_review(*args, **kwargs):
        raise LlmInvalidJson("malformed critic response")

    monkeypatch.setattr(
        "styleforge.agentic.agents.extension.item_review.BatchOutfitReviewer.review",
        invalid_review,
    )
    anchor = {"item_id": "anchor", "name": "Navy dress", "item_type": "dress"}
    shoe = {"item_id": "shoe", "name": "Black shoes", "item_type": "shoes"}
    agent1 = Agent1TaskOutput(
        task_type=TaskType.ITEM_ADVICE,
        intent_summary="item advice",
        facts={
            "anchor_item": anchor,
            "compatible_items_by_slot": {"footwear": [shoe]},
            "output_target_count": 1,
        },
        candidate_item_ids=["anchor", "shoe"],
    )
    shipped = {
        "extension_result": {
            "status": "completed",
            "summary": "grounded candidate",
            "result": {
                "status": "completed",
                "title": "Navy dress styling",
                "summary": "grounded candidate",
                "anchor_item": anchor,
                "anchor_source": "wardrobe",
                "compatible_items_by_slot": {"footwear": [shoe]},
                "sample_outfits": [{
                    "outfit_id": "look-1",
                    "item_ids": ["anchor", "shoe"],
                    "reasoning": "Grounded wardrobe combination.",
                }],
            },
        }
    }

    reviewed = review_item_advice(object(), {}, agent1, shipped)

    result = reviewed["extension_result"]["result"]
    assert result["review_status"] == "unavailable"
    assert result["sample_outfits"][0]["review_status"] == "unreviewed"
    assert result["quality_review"][-1]["error_type"] == "LlmInvalidJson"


def test_fit_goal_retrieval_promotes_evidenced_support_without_keyword_rules():
    anchor = make_item("anchor", "dress", "Evening dress", "green")
    blazer = make_item("blazer", "outwear", "Tailored blazer", "olive")
    coat = make_item("coat", "outwear", "Insulated long coat", "navy", description="Padded lining")

    class Semantic:
        calls = 0

        def search_many(self, queries, groups, **kwargs):
            self.calls += 1
            assert len(queries) == 2 and all(len(group) == 2 for group in groups)
            return [
                WardrobeRetrievalOutcome(
                    item_ids=["blazer", "coat"], matched=2, mode="semantic", semantic_available=True,
                    final_scores={"blazer": .99, "coat": .6},
                ),
                WardrobeRetrievalOutcome(
                    item_ids=["coat", "blazer"], matched=2, mode="semantic", semantic_available=True,
                    final_scores={"coat": 1.0, "blazer": .1},
                ),
            ]

    semantic = Semantic()
    grouped, evidence = _rank_compatibility_support(
        anchor, [blazer, coat], {"outerwear"}, core_slots={"outerwear"},
        core_templates=(("outerwear",),), wardrobe_retriever=semantic, connection=None,
        context_query="evening outfit", fit_goals=[{
            "slot": "outerwear", "source_text": "需要适配低温环境", "goal": "提供足够覆盖",
            "priority": "required", "evidence_basis": "visible_assessment",
        }],
    )
    assert semantic.calls == 1
    assert grouped["outerwear"][0]["item_id"] == "coat"
    assert grouped["outerwear"][0]["fit_goal_score"] == 100.0
    assert evidence["fit_goal_slots"] == ["outerwear"]
    assert evidence["mean_top_fit_goal_score"] == 100.0


def test_scenario_contract_rejects_unasked_scenes_unknown_ids_and_hidden_conditions():
    facts = Agent1TaskOutput(task_type=TaskType.WARDROBE_COMPATIBILITY,
                             intent_summary="判断", facts={"request": "参加音乐会和展览"})
    valid = {"source_text": "音乐会", "fit": "conditional", "reasoning": "鞋型待确认",
             "conditions": ["确认鞋型"], "evidence_item_ids": ["dress"],
             "alternative_item_ids": []}
    result = {"scenario_fit": "conditional", "scenario_assessments": [valid]}
    assert _validate_compatibility(result, {"dress"}, facts) == []
    for updates in ({"source_text": "婚礼"}, {"evidence_item_ids": ["outside"]},
                    {"conditions": []}):
        assert _validate_compatibility(
            {**result, "scenario_assessments": [{**valid, **updates}]}, {"dress"}, facts,
        )
    assert _validate_compatibility({**result, "scenario_fit": "supported"}, {"dress"}, facts)
    facts.facts["requested_scenarios"] = ["音乐会", "展览"]
    assert _validate_compatibility({**result, "status": "completed"}, {"dress"}, facts)
    complete = {**result, "status": "completed", "scenario_assessments": [valid,
                {**valid, "source_text": "展览", "fit": "supported", "conditions": []}]}
    assert _validate_compatibility(complete, {"dress"}, facts) == []


@pytest.mark.parametrize("missing", [[], [{"id": "slot:footwear", "label": "鞋履"}]])
def test_gap_structure_and_scene_are_separate_and_counts_are_not_model_echoes(missing):
    agent1 = Agent1TaskOutput(task_type=TaskType.WARDROBE_GAP, intent_summary="分析",
                            facts={"wardrobe_item_count": 50, "slot_counts": {"top": 50},
                                   "missing_elements": missing, "covered_elements": []})
    status = "gaps" if missing else "covered"
    result = _inflate_gap_result(agent1, "completed", {
        "structural_status": status, "summary": "仅结构判断，不保证功能。",
        "unknown_requirements": ["鞋底防滑证据未知"],
    })
    assert result["wardrobe_item_count"] == 50
    assert result["gap_count"] == len(missing)
    assert _validate_gap(agent1, result, set()) == []
    assert _validate_gap(agent1, {**result, "structural_status": "covered" if missing else "gaps"}, set())
    schema = _closing_schema(TaskType.WARDROBE_GAP)["properties"]["result"]
    assert "structural_status" in schema["required"]
    assert "slot_counts" not in schema["properties"]
    assert "covered_elements" not in schema["properties"]


def test_rendered_facts_include_functional_source_description_and_full_scope():
    prompt = _format_extension_fact_body({
        "candidate_item": {"name": "Shoes", "description": "Non-slip outsole"},
        "compatible_items_by_slot": {"footwear": [
            {"item_id": "shoe", "name": "Real shoe", "description": "Cushioned support",
             "fit_goal_score": 91.5}]},
        "existing_same_slot_count": 90,
        "existing_same_slot_items": [{"item_id": "shoe", "name": "Real shoe"}],
        "support_retrieval": {"semantic_available": True}, "missing_elements": [],
    })
    assert "Non-slip outsole" in prompt and "Cushioned support" in prompt
    assert "fit_goal检索相关度=91.50" in prompt and "不证明已满足" in prompt
    assert "全库数量=90" in prompt and "对照样本=1" in prompt
    assert "structural_status=covered" in prompt
    assert "不证明功能重复" in prompt


def test_covered_elements_do_not_keep_missing_item_replenishment_advice():
    class Knowledge:
        def search(self, *args, **kwargs):
            return [], []

    route = TaskRoute(TaskType.WARDROBE_GAP, "wardrobe_gap_subgraph", 1, "llm_semantic_route:gap", ())
    output = _analyze_gap(TaskExecutionInput(user_id="u", request="检查通勤衣柜缺口"),
                          route, [make_item("top", "top"), make_item("pants", "pants"),
                                  make_item("shoes", "shoes")], Knowledge())
    assert len(output.facts["covered_elements"]) == 3
    assert output.facts["missing_elements"] == []
    for element in output.facts["covered_elements"]:
        assert "priority" not in element and "suggestion" not in element
        assert element["scenario_verified"] is False


def test_generic_gap_request_returns_bounded_structural_audit_without_scenario():
    class Knowledge:
        def search(self, *args, **kwargs):
            return [], []

    route = TaskRoute(TaskType.WARDROBE_GAP, "wardrobe_gap_subgraph", 1,
                      "llm_semantic_route:gap", (), {"scenarios": []})
    output = _analyze_gap(
        TaskExecutionInput(user_id="u", request="我想知道衣橱还缺什么，但不要泛泛列清单。"),
        route, [make_item("top", "top"), make_item("shoes", "shoes")], Knowledge(),
    )
    assert output.needs_clarification is False
    assert output.clarification_question == ""
    assert output.facts["missing_elements"]


def test_daily_complete_outfit_gap_is_a_valid_general_audit_goal():
    class Knowledge:
        def search(self, *args, **kwargs):
            return [], []

    route = TaskRoute(
        TaskType.WARDROBE_GAP,
        "wardrobe_gap_subgraph",
        1,
        "hybrid_route:session_task_resume",
        (),
        {"scenarios": []},
    )
    output = _analyze_gap(
        TaskExecutionInput(
            user_id="u",
            request=(
                "分析这个衣橱为什么无法组成日常完整搭配，先说最关键的功能缺口。"
                "本轮补充：继续刚才的缺口分析，按已经读取的衣橱证据往下做。"
            ),
        ),
        route,
        [make_item("earrings", "jewellery"), make_item("bag", "bag")],
        Knowledge(),
    )

    assert output.needs_clarification is False
    assert output.facts["wardrobe_item_count"] == 2
    assert {gap["id"] for gap in output.facts["missing_elements"]} >= {
        "core:top_variety", "core:bottom_variety", "core:footwear_variety",
    }


def test_business_trip_gap_separates_structure_from_scenario_capabilities():
    class Knowledge:
        def search(self, *args, **kwargs):
            return [], []

    route = TaskRoute(TaskType.WARDROBE_GAP, "wardrobe_gap_subgraph", 1,
                      "hybrid_route:session_task_resume", (), {"scenarios": ["商务差旅"]})
    output = _analyze_gap(
        TaskExecutionInput(
            user_id="u",
            request="我想知道衣橱还缺什么。补充：三天商务差旅、温差大、只带登机箱。",
        ),
        route,
        [make_item("top-1", "top"), make_item("top-2", "top"),
         make_item("pants-1", "pants"), make_item("pants-2", "pants"),
         make_item("shoes-1", "shoes"), make_item("shoes-2", "shoes"),
         make_item("coat", "outwear")],
        Knowledge(),
    )

    assert output.needs_clarification is False
    assert output.facts["missing_elements"] == []
    assert {gap["id"] for gap in output.facts["scenario_gaps"]} == {
        "scenario:business_formality",
        "scenario:temperature_layering",
        "scenario:carry_on_capacity",
    }
    assert all(gap["evidence_status"] == "unverified" for gap in output.facts["scenario_gaps"])
    inflated = _inflate_gap_result(output, "completed", {
        "structural_status": "covered",
        "summary": "场景能力仍需验证。",
        "scenario_assessment": "逐项检查商务正式度、温差分层和登机箱复用。",
        "unknown_requirements": [],
        "actionable_suggestions": [],
        "limitations": [],
    })
    assert len(inflated["scenario_gaps"]) == 3
    assert _validate_gap(output, inflated, set(output.candidate_item_ids)) == []


def test_gap_analysis_consumes_router_owned_walking_capability() -> None:
    class Knowledge:
        def search(self, *args, **kwargs):
            return [], []

    route = TaskRoute(
        TaskType.WARDROBE_GAP,
        "wardrobe_gap_subgraph",
        1,
        "hybrid_route:session_task_resume",
        (),
        {
            "task_spec": {
                "scenarios": ["高频步行"],
                "fit_goals": [{
                    "slot": "footwear",
                    "source_text": "高频步行",
                    "goal": "适合高频步行的实穿性",
                    "priority": "required",
                    "evidence_basis": "product_verification",
                    "capability": "comfort",
                }],
            },
        },
    )

    output = _analyze_gap(
        TaskExecutionInput(user_id="u", request="最近主要是高频步行没衣服穿。"),
        route,
        [make_item("top", "top"), make_item("pants", "pants"),
         make_item("shoes", "shoes")],
        Knowledge(),
    )

    assert output.resolved_target["analysis_mode"] == "targeted"
    assert output.resolved_target["scenarios"] == ["高频步行"]
    assert output.facts["scenario_gaps"] == [{
        "id": "scenario:comfort:footwear",
        "label": "舒适与支撑能力",
        "scenario": "高频步行",
        "gap_type": "capability_unverified",
        "priority": "high",
        "evidence_status": "unverified",
        "reason": "衣橱品类和数量不能证明鞋履已经满足“适合高频步行的实穿性”；需要逐件核对目录或试穿证据。",
        "action": "先从现有衣橱筛选能够支持“适合高频步行的实穿性”的鞋履单品并实际验证；只有没有合格候选时才列为购买缺口。",
    }]


def test_commute_rotation_is_a_prioritized_capacity_gap_not_a_fake_missing_category():
    class Knowledge:
        def search(self, *args, **kwargs):
            return [], []

    route = TaskRoute(TaskType.WARDROBE_GAP, "wardrobe_gap_subgraph", 1,
                      "llm_semantic_route:gap", (), {"scenarios": ["五天通勤"]})
    output = _analyze_gap(
        TaskExecutionInput(user_id="u", request="这套小衣橱要撑五天通勤轮换，按优先级告诉我缺什么。"),
        route,
        [make_item("top", "top"), make_item("bottom", "pants"), make_item("shoe", "shoes")],
        Knowledge(),
    )

    assert output.facts["missing_elements"] == []
    assert output.facts["scenario_gaps"] == [{
        "id": "scenario:rotation_capacity",
        "label": "目标周期的轮换容量证据缺口",
        "scenario": "多日通勤轮换",
        "gap_type": "capacity_unverified",
        "priority": "high",
        "evidence_status": "unverified",
        "reason": "已有上装、下装和鞋履品类不等于能满足目标周期的换洗、磨损与交叉复用。",
        "action": "先按目标周期排出每日组合并核对换洗频率；若无法覆盖，再优先补充复用率最高的上装或下装。",
    }]


def test_style_reference_never_enters_outfit_pool():
    class Knowledge:
        def search(self, *args, **kwargs):
            return [], []

    route = TaskRoute(TaskType.STYLE_ADVICE, "style_advice_subgraph", 1,
                      "llm_semantic_route:style", (), {"style_reference_only": True})
    output = _analyze_style_or_item(
        TaskExecutionInput(user_id="u", request="按这件的风格搭，不穿这件", item_id="ref"),
        route, [make_item("ref", "top"), make_item("other", "top"),
                make_item("pants", "pants"), make_item("shoes", "shoes")], Knowledge(),
    )
    assert output.facts["style_reference_only"]["item_id"] == "ref"
    assert "ref" not in output.candidate_item_ids
    assert "other" in output.candidate_item_ids


def test_rain_capability_is_not_inferred_from_item_count():
    from styleforge.tools.extension_analysis import _scenario_gap_requirements
    rows = _scenario_gap_requirements("我主要想知道防雨外套、鞋和替换层齐不齐。")
    assert {r["id"] for r in rows} >= {"scenario:rain:outerwear", "scenario:rain:footwear", "scenario:rain:spare"}
    assert all(r["evidence_status"] == "unverified" for r in rows if r["id"].startswith("scenario:rain:"))


def test_actionable_style_request_without_activity_context_requires_one_clarification():
    class Knowledge:
        def search(self, *args, **kwargs):
            return [], []

    route = TaskRoute(TaskType.STYLE_ADVICE, "style_advice_subgraph", 1,
                      "llm_semantic_route:style", (), {"scenarios": []})
    output = _analyze_style_or_item(
        TaskExecutionInput(user_id="u", request="结合我的衣服搭一套日常港风复古。"),
        route, [make_item("top", "top"), make_item("pants", "pants"),
                make_item("shoes", "shoes")], Knowledge(),
    )
    assert output.needs_clarification is True
    assert "久走" in output.clarification_question


def test_style_candidates_execute_forbidden_footwear_constraint() -> None:
    class Knowledge:
        def search(self, *args, **kwargs):
            return [], []

    constraint = {
        "slot": "footwear",
        "source_text": "不穿高跟鞋",
        "include_any": [],
        "exclude_any": ["high heel", "stiletto", "4 inch heel"],
    }
    route = TaskRoute(
        TaskType.STYLE_ADVICE,
        "style_advice_subgraph",
        1,
        "hybrid_route:session_task_resume",
        (),
        {"item_constraints": [constraint], "required_slots": ["footwear"]},
    )
    wardrobe = [
        make_item("top", "top", "White shirt"),
        make_item("bottom", "pants", "Black trousers"),
        make_item("flat", "shoes", "Flat loafers", description="flat penny loafer"),
        make_item("heel", "shoes", "Patent pumps", description="4 inch high heel stiletto"),
    ]

    output = _analyze_style_or_item(
        TaskExecutionInput(
            user_id="u",
            request="港风复古用于周末约会，需要久走，不穿高跟鞋。",
        ),
        route,
        wardrobe,
        Knowledge(),
    )

    assert "flat" in output.candidate_item_ids
    assert "heel" not in output.candidate_item_ids
    assert output.facts["semantic_item_constraints"] == [constraint]


def test_multi_use_item_request_asks_once_and_retrieves_optional_variation() -> None:
    class Knowledge:
        def search(self, *args, **kwargs):
            return [], []

    wardrobe = [
        make_item("tee", "top", "速干运动短袖"),
        make_item("shorts", "pants", "黑色运动短裤"),
        make_item("trainer", "shoes", "缓震训练鞋"),
        make_item("sneaker", "shoes", "轻量运动鞋"),
        make_item("cap", "hats", "户外运动帽"),
    ]
    first_route = TaskRoute(
        TaskType.ITEM_ADVICE,
        "item_advice_subgraph",
        1,
        "llm_semantic_route:item_advice",
        (),
        {"scenarios": [], "task_spec": {"task_type": "item_advice"}},
    )
    first = _analyze_style_or_item(
        TaskExecutionInput(
            user_id="u",
            request="这件速干短袖还能怎么搭？我想多用几次。",
            item_id="tee",
            max_results=3,
        ),
        first_route,
        wardrobe,
        Knowledge(),
    )
    assert first.needs_clarification is True
    assert "三种场景" in first.clarification_question
    assert "cap" in first.candidate_item_ids
    draft = _clarification_draft(first, first.model_dump(mode="json"))
    validated = validate_task_result(TaskType.ITEM_ADVICE, draft["result"])
    assert validated["anchor_item"]["item_id"] == "tee"
    assert not isinstance(_try_finalize(first, [], draft), str)

    resumed_route = TaskRoute(
        TaskType.ITEM_ADVICE,
        "item_advice_subgraph",
        1,
        "hybrid_route:session_task_resume",
        (),
        {
            "scenarios": ["室内训练", "户外慢跑", "运动后休闲"],
            "task_spec": {"task_type": "item_advice"},
        },
    )
    resumed = _analyze_style_or_item(
        TaskExecutionInput(
            user_id="u",
            request=(
                "这件速干短袖还能怎么搭？我想多用几次。"
                "本轮补充：室内训练、户外慢跑和运动后休闲。"
            ),
            item_id="tee",
            max_results=3,
        ),
        resumed_route,
        wardrobe,
        Knowledge(),
    )
    assert resumed.needs_clarification is False
    assert resumed.facts["available_distinct_outfit_count"] >= 3
    assert resumed.facts["requested_scenarios"] == ["室内训练", "户外慢跑", "运动后休闲"]


def test_style_analysis_request_does_not_force_clarification():
    class Knowledge:
        def search(self, *args, **kwargs):
            return [], []

    route = TaskRoute(TaskType.STYLE_ADVICE, "style_advice_subgraph", 1,
                      "llm_semantic_route:style", (), {"scenarios": []})
    output = _analyze_style_or_item(
        TaskExecutionInput(user_id="u", request="先帮我分析现有冬装里哪些元素能做中世纪灵感。"),
        route, [make_item("coat", "outwear"), make_item("shoes", "shoes")], Knowledge(),
    )
    assert output.needs_clarification is False
