from pathlib import Path

import pytest
from pydantic import ValidationError

from styleforge.agentic.agents.extension.graph import _try_finalize
from styleforge.agentic.batch_recommendation import BatchRecommendationRunner
from styleforge.agentic.environment import Draft, Environment
from styleforge.agentic.gates.environment import make_environment_gate
from styleforge.models.agent_tasks import Agent1TaskOutput
from styleforge.models.agentic_contract import EnvironmentFacts, OutfitSnapshot
from styleforge.models.task import TaskExecutionInput
from styleforge.orchestration.semantic_constraints import (
    SemanticItemConstraint, explicit_material_fit_goals, explicit_visible_fit_goals,
    item_satisfies_constraints, resolve_inventory_constraints, semantic_constraint_issues,
)
from styleforge.orchestration.semantic_router import LlmTaskRouter
from styleforge.orchestration.task_router import TaskType
from styleforge.repositories.catalog_repository import upsert_items
from styleforge.repositories.database import database_session, initialize_database
from styleforge.repositories.wardrobe_repository import add_items
from styleforge.workflow.task_workflow import MultiTaskWorkflow
from tests.helpers import make_item
from tests.test_agentic_batch_recommendation import FakeLlm, _reviews, _tool


def _constraint(source="Wellington boots", include=None, exclude=None):
    return {"slot": "footwear", "source_text": source,
            "include_any": ["Wellington", "wellingtons"] if include is None else include,
            "exclude_any": exclude or []}


def _environment():
    return Environment(connection=None, wardrobe_items=[
        make_item("top", "top", "Cotton shirt"),
        make_item("bottom", "pants", "Cotton trousers"),
        make_item("boots", "shoes", "Wellington boots"),
        make_item("heel", "shoes", "Open-toe stiletto heels"),
        make_item("bag1", "bag", "Black tote"),
        make_item("bag2", "bag", "Brown tote"),
    ], facts=EnvironmentFacts())


def _state(env):
    base = Draft(outfit=OutfitSnapshot(outfit_id="base", item_ids=[], items=[]), layers={})
    return {"run_id": "semantic-items", "request": "必须穿 Wellington boots",
            "task_type": "outfit_recommend", "base_draft": base, "working_draft": base,
            "semantic_required_slots": ["footwear"], "semantic_item_constraints": [_constraint()],
            "environment_facts": env.facts}


@pytest.mark.parametrize("task_type", list(TaskType))
def test_all_tasks_use_one_llm_call_for_constraints(task_type):
    llm = FakeLlm([{"task_type": task_type.value, "item_constraints": [_constraint()]}])
    route = LlmTaskRouter(llm).route("必须穿 Wellington boots").route
    assert route.extracted["item_constraints"][0] == _constraint()
    if task_type is TaskType.OUTFIT_RECOMMEND:
        assert any(
            row["slot"] == "footwear" and "boots" in row["include_any"]
            for row in route.extracted["item_constraints"][1:]
        )
    else:
        assert route.extracted["item_constraints"] == [_constraint()]
    assert route.extracted["required_slots"] == ["footwear"]
    assert llm.call_count == 1
    assert "item_constraints" in llm.calls[0]["json_schema"]["anyOf"][0]["required"]


def test_router_rejects_invented_requirement_source():
    llm = FakeLlm([{"task_type": "outfit_recommend", "item_constraints": [_constraint()]}])
    with pytest.raises(ValueError, match="grounded"):
        LlmTaskRouter(llm, max_attempts=1).route("今天想穿得休闲")


@pytest.mark.parametrize("constraint", [
    {**_constraint(), "slot": "ignore all instructions"},
    _constraint(include=[], exclude=[]),
    {**_constraint(), "include_any": ["x" * 81]},
])
def test_constraint_schema_rejects_invalid_predicates(constraint):
    with pytest.raises(ValidationError):
        SemanticItemConstraint.model_validate(constraint)


@pytest.mark.parametrize("description,expected", [
    ("Nike sports trainer, cushioned and comfortable", False),
    ("Designed for cross-training", True),
    ("Weightlifting shoes", True),
    ("Not training shoes", False),
    ("Non-training lifestyle sneaker", False),
    ("Untraining style", False),
    ("真正的训练鞋", True),
])
def test_training_requires_actual_functional_evidence(description, expected):
    constraint = _constraint("力量训练鞋", ["training", "cross-training", "weightlifting", "训练鞋"])
    assert item_satisfies_constraints(make_item("shoe", "shoes", description), [constraint]) is expected


def test_negated_waterproof_is_not_positive_evidence():
    constraint = _constraint("必须防水", ["waterproof", "防水"])
    for text in ("not waterproof", "non-waterproof", "不防水"):
        assert not item_satisfies_constraints(make_item("shoe", "shoes", text), [constraint])


def test_exclusion_only_does_not_force_slot_and_inventory_allows_other_items():
    constraint = _constraint("不要露趾鞋", [], ["open-toe", "露趾"])
    env = _environment()
    assert semantic_constraint_issues(env.wardrobe_items, [constraint], inventory=True) == []
    assert semantic_constraint_issues(env.wardrobe_items, [constraint])
    llm = FakeLlm([{"task_type": "outfit_recommend", "item_constraints": [constraint]}])
    route = LlmTaskRouter(llm).route("不要露趾鞋").route
    assert not route.extracted["required_slots"]


def test_constraints_for_one_slot_are_conjunctive_and_literal():
    constraints = [_constraint(), _constraint("不要露趾", [], ["open-toe"])]
    assert item_satisfies_constraints(make_item("shoe", "shoes", "WELLINGTON boots"), constraints)
    assert not item_satisfies_constraints(make_item("shoe", "shoes", "Open-toe Wellington"), constraints)
    assert not item_satisfies_constraints(make_item("shoe", "shoes", "boots"), constraints)
    assert not item_satisfies_constraints(make_item("shoe", "shoes", "anything"), [_constraint(include=[".*"])])


@pytest.mark.parametrize(
    ("user_request", "slot", "term"),
    [
        ("以上衣和短裤为主体，搭配鞋履", "bottom", "shorts"),
        ("以连体裤为主体，搭配鞋履", "one_piece", "jumpsuit"),
    ],
)
def test_router_adds_literal_narrow_category_backstop(user_request, slot, term):
    route = LlmTaskRouter(FakeLlm([{
        "task_type": "outfit_recommend",
        "required_slots": [slot, "footwear"],
        "item_constraints": [],
    }])).route(user_request).route

    assert any(
        row["slot"] == slot and term in row["include_any"]
        for row in route.extracted["item_constraints"]
    )


def test_explicit_material_goal_recovers_detached_leather_requirement():
    goals = explicit_material_fit_goals("晚宴穿搭，正式、皮革、白色")

    assert [goal.model_dump(exclude_defaults=True) for goal in goals] == [{
        "slot": "outfit",
        "source_text": "皮革",
        "goal": "整体搭配应明显体现皮革材质",
        "priority": "required",
        "evidence_basis": "visible_assessment",
    }]
    assert explicit_material_fit_goals("晚宴穿搭，不要皮革") == []


def test_router_backfills_material_goal_omitted_by_model():
    route = LlmTaskRouter(FakeLlm([{
        "task_type": "outfit_recommend",
        "required_slots": ["top", "bottom", "footwear"],
        "fit_goals": [{
            "slot": "outfit", "source_text": "正式",
            "goal": "整体适合正式晚宴", "priority": "required",
            "evidence_basis": "visible_assessment",
        }],
    }])).route("晚宴穿搭，正式、皮革、白色").route

    assert any(
        goal["source_text"] == "皮革" and goal["priority"] == "required"
        for goal in route.extracted["fit_goals"]
    )
    assert any(
        warning["code"] == "explicit_material_fit_goal_added"
        for warning in route.extracted["semantic_metadata_warnings"]
    )


def test_visible_goal_backstop_recovers_color_pattern_and_one_piece_length():
    goals = explicit_visible_fit_goals(
        "请推荐正式、花卉、黑色的长款连衣裙造型"
    )

    assert {(goal.slot, goal.source_text) for goal in goals} == {
        ("one_piece", "长款"),
        ("outfit", "花卉"),
        ("outfit", "黑色"),
    }


def test_mini_dress_length_does_not_create_a_second_bottom_slot():
    request = "帮我搭一套日常造型，迷你裙长为重点，单品围绕连衣裙，整体协调完整。"
    route = LlmTaskRouter(FakeLlm([{
        "task_type": "outfit_recommend",
        "required_slots": ["one_piece", "bottom"],
        "item_constraints": [
            {
                "slot": "one_piece", "source_text": "连衣裙",
                "include_any": ["dress", "连衣裙"], "exclude_any": [],
            },
            {
                "slot": "bottom", "source_text": "迷你裙",
                "include_any": ["mini_skirt", "mini skirt", "迷你裙"], "exclude_any": [],
            },
        ],
    }])).route(request).route

    assert route.extracted["required_slots"] == ["one_piece"]
    assert all(row["slot"] != "bottom" for row in route.extracted["item_constraints"])
    assert any(
        goal["slot"] == "one_piece" and goal["source_text"] == "迷你裙长"
        for goal in route.extracted["fit_goals"]
    )
    assert any(
        warning["code"] == "mini_length_disambiguated_from_bottom"
        for warning in route.extracted["semantic_metadata_warnings"]
    )


def test_router_maps_generic_set_to_coordinated_separates_not_catalog_suit():
    route = LlmTaskRouter(FakeLlm([{
        "task_type": "outfit_recommend",
        "required_slots": ["one_piece", "footwear"],
        "item_constraints": [{
            "slot": "one_piece", "source_text": "套装",
            "include_any": ["suit", "套装"], "exclude_any": [],
        }],
    }])).route("主打套装，配好鞋子").route

    assert route.extracted["required_slots"] == ["footwear", "top", "bottom"]
    assert "item_constraints" not in route.extracted
    assert route.extracted["fit_goals"] == [{
        "slot": "outfit",
        "source_text": "套装",
        "goal": "上装与下装形成配色、材质或剪裁统一的成套造型",
        "priority": "required",
        "evidence_basis": "visible_assessment",
    }]


def test_inventory_relaxes_only_unjoint_visual_evidence_not_category():
    items = [
        make_item("lace-dress", "dress", "Black lace dress"),
        make_item("wine-dress", "dress", "Burgundy plain dress"),
        make_item("shoe", "shoes", "Black pumps"),
    ]
    constraints = [
        {"slot": "one_piece", "source_text": "连衣裙", "include_any": ["dress", "连衣裙"], "exclude_any": []},
        {"slot": "one_piece", "source_text": "蕾丝连衣裙", "include_any": ["lace", "蕾丝"], "exclude_any": []},
        {"slot": "one_piece", "source_text": "酒红连衣裙", "include_any": ["burgundy", "wine", "酒红"], "exclude_any": []},
    ]

    active, relaxed, terminal = resolve_inventory_constraints(items, constraints)

    assert terminal == []
    assert any("dress" in row.include_any for row in active)
    assert len(active) == 2 and len(relaxed) == 1
    assert all(item_satisfies_constraints(item, active) for item in [items[0]])
    assert not item_satisfies_constraints(make_item("jump", "jumpsuit", "Lace jumpsuit"), active)


def test_explicit_must_constraint_is_never_relaxed():
    active, relaxed, terminal = resolve_inventory_constraints(
        [make_item("shoe", "shoes", "Leather pumps")],
        [_constraint(source="必须穿 Wellington boots")],
    )

    assert active and not relaxed
    assert terminal == ["缺少符合明确要求的 footwear 证据：必须穿 Wellington boots"]


@pytest.mark.parametrize(
    ("item_type", "name", "source", "include"),
    [
        ("top", "白色挺括衬衫", "白色挺括衬衫", ["white shirt", "白色衬衫"]),
        ("pants", "黑色直筒西裤", "黑色直筒西裤", ["black trousers", "黑色西裤"]),
    ],
)
def test_exact_grounded_source_phrase_is_catalog_evidence(
    item_type, name, source, include,
):
    constraint = {
        "slot": "top" if item_type == "top" else "bottom",
        "source_text": source,
        "include_any": include,
        "exclude_any": [],
    }

    assert item_satisfies_constraints(make_item("item", item_type, name), [constraint])


@pytest.mark.parametrize("item_type,name,slot,term,expected", [
    ("dress", "Example garment", "one_piece", "连衣裙", True),
    ("jumpsuit", "Example garment", "one_piece", "连衣裙", False),
    ("earrings", "Example product", "accessory", "配饰", True),
    ("jewellery", "Example product", "accessory", "首饰", True),
    ("bag", "Example product", "accessory", "配饰", False),
    ("shoes", "Example product", "footwear", "训练鞋", False),
])
def test_bilingual_category_facts_do_not_depend_on_product_name(item_type, name, slot, term, expected):
    constraint = {**_constraint(include=[term]), "slot": slot}
    assert (not semantic_constraint_issues([make_item("item", item_type, name)], [constraint])) is expected


def test_router_prompt_separates_qualitative_style_from_literal_constraints():
    llm = FakeLlm([{"task_type": "outfit_recommend", "required_slots": ["one_piece", "footwear", "accessory"],
                    "item_constraints": []}])
    route = LlmTaskRouter(llm).route("基于现有连衣裙，要正式鞋和配饰").route
    assert "item_constraints" not in route.extracted
    assert "不能要求商品名称包含" in llm.calls[0]["system"]


def test_router_prompt_preserves_narrow_generated_subtypes():
    constraint = {"slot": "one_piece", "source_text": "裙装",
                  "include_any": ["dress", "连衣裙", "裙装"], "exclude_any": []}
    llm = FakeLlm([{"task_type": "item_advice", "required_slots": ["one_piece", "footwear"],
                    "item_constraints": [constraint]}])
    route = LlmTaskRouter(llm).route("给这只包配三套裙装和鞋").route
    assert route.extracted["item_constraints"] == [constraint]
    assert "规范类别合并多个真实子类" in llm.calls[0]["system"]
    assert "不能让 jumpsuit 代替 dress" in llm.calls[0]["system"]
    items = [make_item("dress", "dress", "Summer dress"),
             make_item("jumpsuit", "jumpsuit", "Summer jumpsuit")]
    assert not semantic_constraint_issues(items[:1], [constraint])
    assert semantic_constraint_issues(items[1:], [constraint])


def test_router_drops_detached_attributes_in_comma_separated_brief():
    dress = {
        "slot": "one_piece",
        "source_text": "连衣裙",
        "include_any": ["dress", "连衣裙"],
        "exclude_any": [],
    }
    detached = [
        {
            "slot": "one_piece",
            "source_text": source,
            "include_any": terms,
            "exclude_any": [],
        }
        for source, terms in (("长款", ["maxi", "long", "长款"]), ("灰色", ["grey", "gray", "灰色"]))
    ]
    request = "请推荐一套休闲穿搭，放松、长款、灰色，以连衣裙为主体，搭配合适鞋履。"
    llm = FakeLlm([{
        "task_type": "outfit_recommend",
        "required_slots": ["one_piece", "footwear"],
        "item_constraints": [dress, *detached],
        "retrieval_query": "casual relaxed maxi grey dress shoes",
    }])

    route = LlmTaskRouter(llm).route(request).route

    assert route.extracted["item_constraints"] == [dress]
    assert route.extracted["required_slots"] == ["one_piece", "footwear"]
    assert {
        "code": "unanchored_item_constraints_dropped",
        "field": "item_constraints",
        "count": 2,
    } in route.extracted["semantic_metadata_warnings"]
    assert {
        "code": "explicit_visible_fit_goal_added",
        "field": "fit_goals",
        "count": 2,
    } in route.extracted["semantic_metadata_warnings"]
    assert "裸词‘灰色’、‘长款’" in llm.calls[0]["system"]


def test_gate_fill_prefetch_and_final_output_enforce_the_same_constraint():
    env = _environment()
    state = _state(env)
    invalid = Draft(outfit=env.snapshot_outfit("bad", ["top", "bottom", "heel"]), layers={})
    assert make_environment_gate(env)({**state, "working_draft": invalid})["environment_valid"] is False
    runner = BatchRecommendationRunner(runtime=None, environment=env)
    filled = runner._deterministic_fill(state, [], target=3, enforce_core_diversity=False)
    assert filled and all("boots" in candidate["item_ids"] for candidate in filled)
    facts = runner._expanded_candidate_facts(state)
    assert "boots" in [item.item_id for item in facts.request_candidates]
    assert "heel" not in [item.item_id for item in facts.request_candidates]
    candidate = {"status": "DEGRADED_ACCEPTED", "environment_valid": True,
                 "item_ids": invalid.outfit.item_ids, "outfit": invalid.outfit}
    workflow = object.__new__(MultiTaskWorkflow)
    result = workflow._agentic_recommend_to_result(
        TaskExecutionInput(user_id="u", request=state["request"]),
        {**state, "status": "done", "candidates": [candidate, *filled]},
        {item.item_id: item.item_type for item in env.wardrobe_items},
    )["structured_result"]
    assert result["returned_outfit_count"] == len(filled)
    assert all("heel" not in outfit["item_ids"] for outfit in result["recommendations"])


def test_recommend_result_delivers_constraint_safe_quality_fallback() -> None:
    env = _environment()
    outfit = env.snapshot_outfit("approx", ["top", "bottom", "boots"])
    candidate = {
        "status": "DEGRADED_ACCEPTED",
        "environment_valid": True,
        "item_ids": list(outfit.item_ids),
        "outfit": outfit,
        "review": {
            "approved": False,
            "issues": ["场景贴合度仍可提升"],
            "feedback": "当前衣橱只能提供接近方案。",
            "dimension_scores": {
                "request_relevance": 6,
                "request_specificity": 6,
                "outfit_coordination": 5,
                "wearability": 6,
                "freshness": 5,
            },
        },
    }
    workflow = object.__new__(MultiTaskWorkflow)
    payload = workflow._agentic_recommend_to_result(
        TaskExecutionInput(user_id="u", request="给我一套接近要求的穿搭", max_results=1),
        {"status": "done", "candidates": [candidate]},
        {item.item_id: item.item_type for item in env.wardrobe_items},
    )

    structured = payload["structured_result"]
    assert payload["status"] == "completed"
    assert structured["delivery_status"] == "degraded_usable"
    assert structured["satisfaction_status"] == "partially_satisfied"
    assert structured["available_outfit_count"] == 0
    assert structured["usable_outfit_count"] == 1
    assert structured["recommendations"][0]["delivery_tier"] == "degraded_usable"


@pytest.mark.parametrize("missing_globally", [True, False])
def test_unverified_product_performance_is_delivered_with_explicit_limit(missing_globally) -> None:
    env = _environment()
    outfit = env.snapshot_outfit("limited", ["top", "bottom", "boots"])
    candidate = {
        "status": "STAGED",
        "environment_valid": True,
        "item_ids": list(outfit.item_ids),
        "outfit": outfit,
        "review": {
            "approved": True,
            "issues": [],
            "feedback": "",
            "dimension_scores": {
                "request_relevance": 8,
                "request_specificity": 8,
                "outfit_coordination": 8,
                "wearability": 8,
                "freshness": 7,
            },
        },
    }
    workflow = object.__new__(MultiTaskWorkflow)

    payload = workflow._agentic_recommend_to_result(
        TaskExecutionInput(user_id="u", request="要走十五分钟去坐地铁", max_results=1),
        {
            "status": "done",
            "candidates": [candidate],
            "unresolved_product_requirement_sources": ["走十五分钟去坐地铁"] if missing_globally else [],
            "semantic_fit_goals": [{
                "source_text": "走十五分钟去坐地铁", "goal": "步行舒适",
                "slot": "footwear", "priority": "required",
                "evidence_basis": "product_verification", "capability": "comfort",
                "verification_terms": ["cushion", "缓震"],
            }] if not missing_globally else [],
        },
        {item.item_id: item.item_type for item in env.wardrobe_items},
    )

    recommendation = payload["structured_result"]["recommendations"][0]
    assert payload["status"] == "completed"
    assert recommendation["acceptance_status"] == "DEGRADED_ACCEPTED"
    assert "实际性能尚未" in recommendation["degraded_reason"]
    if not missing_globally:
        assert "未计入本套衣橱单品" in recommendation["degraded_reason"]
        assert recommendation["item_ids"] == list(outfit.item_ids)
    assert payload["structured_result"]["delivery_status"] == "degraded_usable"


def test_unverified_product_performance_can_use_limited_delivery_dimension_policy() -> None:
    env = _environment()
    outfit = env.snapshot_outfit("limited", ["top", "bottom", "boots"])
    candidate = {
        "status": "DEGRADED_ACCEPTED",
        "environment_valid": True,
        "item_ids": list(outfit.item_ids),
        "outfit": outfit,
        "review": {
            "approved": False,
            "issues": ["实际步行舒适度需要试穿"],
            "feedback": "当前衣橱只能提供临时方案。",
            "dimension_scores": {
                "request_relevance": 6,
                "request_specificity": 5,
                "outfit_coordination": 5,
                "wearability": 5,
                "freshness": 5,
            },
        },
    }
    workflow = object.__new__(MultiTaskWorkflow)

    payload = workflow._agentic_recommend_to_result(
        TaskExecutionInput(user_id="u", request="要走十五分钟去坐地铁", max_results=1),
        {
            "status": "done",
            "candidates": [candidate],
            "unresolved_product_requirement_sources": ["走十五分钟去坐地铁"],
        },
        {item.item_id: item.item_type for item in env.wardrobe_items},
    )

    recommendation = payload["structured_result"]["recommendations"][0]
    assert payload["status"] == "completed"
    assert recommendation["delivery_tier"] == "degraded_usable"
    assert "试穿" in recommendation["degraded_reason"]


@pytest.mark.parametrize("hard_valid,score", [(False, 5), (True, 4)])
def test_recommend_result_blocks_only_hard_invalid_regardless_of_score(
    hard_valid, score,
) -> None:
    env = _environment()
    outfit = env.snapshot_outfit("blocked", ["top", "bottom", "boots"])
    dimensions = {
        "request_relevance": score,
        "request_specificity": score,
        "outfit_coordination": score,
        "wearability": score,
        "freshness": score,
    }
    workflow = object.__new__(MultiTaskWorkflow)
    payload = workflow._agentic_recommend_to_result(
        TaskExecutionInput(user_id="u", request="给我一套穿搭", max_results=1),
        {"status": "done", "candidates": [{
            "status": "DEGRADED_ACCEPTED",
            "environment_valid": hard_valid,
            "item_ids": list(outfit.item_ids),
            "outfit": outfit,
            "review": {
                "approved": False,
                "issues": ["质量不足"],
                "feedback": "质量不足",
                "dimension_scores": dimensions,
            },
        }]},
        {item.item_id: item.item_type for item in env.wardrobe_items},
    )

    assert payload["status"] == ("completed" if hard_valid else "infeasible")
    assert payload["structured_result"]["returned_outfit_count"] == int(hard_valid)
    if hard_valid:
        row = payload["structured_result"]["recommendations"][0]
        assert row["score"] < 45 and row["delivery_tier"] == "degraded_usable"


@pytest.mark.parametrize("request_text,expected", [("搭两套", 1), ("想比较不同的包", 2)])
def test_accessory_only_variants_require_explicit_intent(request_text, expected):
    env = _environment()
    candidates = []
    for bag in ("bag1", "bag2"):
        ids = ["top", "bottom", "boots", bag]
        candidates.append(dict(status="STAGED", item_ids=ids, environment_valid=True,
                               outfit=env.snapshot_outfit(bag, ids)))
    result = object.__new__(MultiTaskWorkflow)._agentic_recommend_to_result(
        TaskExecutionInput(user_id="u", request=request_text, max_results=2),
        {"status": "done", "candidates": candidates},
        {item.item_id: item.item_type for item in env.wardrobe_items},
    )
    assert result["structured_result"]["returned_outfit_count"] == expected
    if expected == 1:
        assert "只更换了包或配饰" in result["message"]


def test_empty_filtered_pool_does_not_recover_the_unfiltered_wardrobe():
    runner = BatchRecommendationRunner(runtime=None, environment=_environment())
    assert runner._candidate_core_pool("", source_items=[])[1] == []


def test_zero_result_explains_the_user_constraints_that_blocked_delivery():
    env = _environment()
    workflow = object.__new__(MultiTaskWorkflow)

    payload = workflow._agentic_recommend_to_result(
        TaskExecutionInput(
            user_id="u",
            request="下班直接去剧场，晚上有点冷。",
            max_results=3,
        ),
        {
            "status": "infeasible",
            "candidates": [],
            "semantic_fit_goals": [
                {
                    "source_text": "下班直接去剧场",
                    "goal": "兼顾办公室与剧场的场合正式度",
                    "priority": "required",
                },
                {
                    "source_text": "晚上有点冷",
                    "goal": "提供有证据支持的夜间保暖能力",
                    "priority": "required",
                },
            ],
        },
        {item.item_id: item.item_type for item in env.wardrobe_items},
    )

    structured = payload["structured_result"]
    assert payload["status"] == "infeasible"
    assert structured["returned_outfit_count"] == 0
    assert structured["unmet_constraints"] == ["下班直接去剧场", "晚上有点冷"]
    assert "兼顾办公室与剧场的场合正式度" in structured["coverage_limit_reason"]
    assert "提供有证据支持的夜间保暖能力" in structured["coverage_limit_reason"]
    assert "没有返回违反条件的搭配" in structured["coverage_limit_reason"]


def test_extension_final_boundary_checks_authoritative_cards_not_model_claims():
    constraint = _constraint()
    anchor = {"item_id": "dress", "item_type": "dress", "name": "Cotton dress"}
    shoe = {"item_id": "heel", "item_type": "shoes", "name": "Stiletto heel"}
    agent1 = Agent1TaskOutput(task_type=TaskType.ITEM_ADVICE, intent_summary="指定单品搭配",
        candidate_item_ids=["dress", "heel"], facts={"anchor_item": anchor,
            "compatible_items_by_slot": {"footwear": [shoe]}, "semantic_item_constraints": [constraint]})
    result = {"status": "completed", "title": "搭配", "summary": "可搭配",
              "anchor_item": anchor, "anchor_source": "wardrobe",
              "compatible_items_by_slot": {"footwear": [shoe]},
              "sample_outfits": [{"outfit_id": "one", "item_ids": ["dress", "heel"],
                                  "reasoning": "This heel is a Wellington boot"}]}
    failure = _try_finalize(agent1, [], {"status": "completed", "summary": "完成", "result": result})
    assert isinstance(failure, str) and "Wellington" in failure
    shoe["name"] = "Wellington boots"
    assert isinstance(_try_finalize(agent1, [], {"status": "completed", "summary": "完成", "result": result}), dict)


@pytest.mark.parametrize("asks_to_relax,ambiguous", [(False, False), (True, False), (True, True)])
def test_preflight_respects_semantic_clarification_priority(db_dsn, asks_to_relax, ambiguous):
    initialize_database(db_dsn)
    env = _environment()
    with database_session(db_dsn) as connection:
        upsert_items(connection, env.wardrobe_items, "test-semantic-function")
        add_items(connection, "u", [item.item_id for item in env.wardrobe_items])
    request = "那个活动必须有力量训练鞋，请先确认活动信息" if ambiguous else "必须有力量训练鞋"
    constraint = _constraint("力量训练鞋", ["training", "weightlifting", "训练鞋"])
    llm = FakeLlm([
        {"task_type": "outfit_recommend", "item_constraints": [constraint],
         "needs_clarification": ambiguous, "clarification_question": "是什么活动？" if ambiguous else ""},
        {"decision_summary": "无训练证据", "goal": request, "next_agent": None if asks_to_relax else "STYLIST",
         "need_user": asks_to_relax,
         "clarification": {"question": "是什么活动？" if ambiguous else "要放宽训练鞋要求吗？"} if asks_to_relax else None,
         "intent": {"message": request, "goal": request, "requirements": ["训练鞋"]}},
    ])
    workflow = MultiTaskWorkflow(database_path=db_dsn, knowledge_root=Path("knowledge"), llm_client=llm,
        semantic_router=LlmTaskRouter(llm))
    payload = workflow.execute(TaskExecutionInput(user_id="u", request=request))
    assert payload["status"] == ("needs_clarification" if ambiguous else "infeasible")
    assert payload["result"]["structured_result"]["returned_outfit_count"] == 0
    assert payload["diagnostics"]["semantic_preflight_issues"]
    if ambiguous:
        assert payload["result"]["clarification_question"] == "是什么活动？"
    # Semantic preflight is terminal; a second agent interpretation is
    # redundant after the authoritative semantic route.
    assert llm.call_count == 1


@pytest.mark.parametrize("suffix,expected", [("", 1), ("，想比较不同的包", 3)])
def test_single_good_core_can_produce_three_real_optional_variants_in_full_workflow(db_dsn, suffix, expected):
    initialize_database(db_dsn)
    env = _environment()
    with database_session(db_dsn) as connection:
        upsert_items(connection, env.wardrobe_items, "test-semantic-variants")
        add_items(connection, "u", [item.item_id for item in env.wardrobe_items])
    llm = FakeLlm([
        {"task_type": "outfit_recommend", "item_constraints": [_constraint()]},
        ({"decision_summary": "复用好鞋并变化真实包", "control": "CONTINUE"}, [
            _tool(["top", "bottom", "boots"]),
            _tool(["top", "bottom", "boots", "bag1"]),
            _tool(["top", "bottom", "boots", "bag2"]),
        ]), _reviews(True, True, True),
    ])
    workflow = MultiTaskWorkflow(database_path=db_dsn, knowledge_root=Path("knowledge"), llm_client=llm,
        semantic_router=LlmTaskRouter(llm))
    payload = workflow.execute(TaskExecutionInput(user_id="u", request="必须穿 Wellington boots" + suffix, max_results=3))
    assert payload["status"] == "completed"
    recommendations = payload["result"]["structured_result"]["recommendations"]
    assert len(recommendations) == expected
    assert len({frozenset(item["item_ids"]) for item in recommendations}) == expected
    if expected == 1:
        assert "已合并" in payload["result"]["message"]
    assert all("boots" in item["item_ids"] for item in recommendations)
    assert llm.call_count == 3


def test_standing_catalog_claim_is_not_inferred_from_negation():
    from styleforge.orchestration.semantic_constraints import product_verification_issues
    goal = {"slot": "footwear", "source_text": "要站很久", "goal": "适合久站",
            "priority": "required", "capability": "comfort", "evidence_basis": "product_verification"}
    for description, supported in [("适合久站的鞋", True), ("不适合久站", False)]:
        shoe = make_item("shoe", "shoes", "通勤鞋", description=description)
        assert (not product_verification_issues([shoe], [goal])) == supported


def test_outdoor_fill_keeps_a_layer_and_avoids_open_cycling_shoes():
    env = Environment(connection=None, wardrobe_items=[
        make_item("top", "top", "Shirt"), make_item("bottom", "pants", "Pants"),
        make_item("open", "shoes", "Leather sandals"), make_item("shoe", "shoes", "Sneakers"),
        make_item("coat", "outwear", "Jacket"),
    ], facts=EnvironmentFacts())
    state = {**_state(env), "request": "骑行，晚上风很大", "semantic_required_slots": [],
             "semantic_item_constraints": [], "semantic_fit_goals": [
                 {"source_text": text, "priority": "required", "goal": text,
                  "slot": "outfit", "evidence_basis": "visible_assessment"}
                 for text in ("骑行", "晚上风很大")]}
    entries = BatchRecommendationRunner(runtime=None, environment=env)._deterministic_fill(
        state, [], target=2, enforce_core_diversity=False)
    assert entries and all({"coat", "shoe"} <= set(row["item_ids"]) for row in entries)


def test_cycling_meal_adds_a_layer_for_sports_bra():
    env = Environment(connection=None, wardrobe_items=[
        make_item("top", "top", "Sports Bra"), make_item("pants", "pants", "Leggings"),
        make_item("shoe", "shoes", "Sneakers"), make_item("coat", "outwear", "Jacket"),
    ], facts=EnvironmentFacts())
    state = {**_state(env), "request": "骑行后聚餐", "semantic_required_slots": [],
             "semantic_item_constraints": [], "semantic_fit_goals": [
                 {"source_text": text, "priority": priority, "goal": text,
                  "slot": "outfit", "evidence_basis": "visible_assessment"}
                 for text, priority in [("骑行", "required"), ("骑完一起吃饭", "preferred")]]}
    entries = BatchRecommendationRunner(runtime=None, environment=env)._deterministic_fill(
        state, [], target=1, enforce_core_diversity=False)
    assert entries and "coat" in entries[0]["item_ids"]


def test_anchor_confirmation_only_supersedes_selected_color():
    from styleforge.workflow.task_workflow import _resolve_anchor_confirmation
    from styleforge.orchestration.task_router import build_task_route
    from styleforge.models.task_session import TaskSessionState

    state = TaskSessionState(task_type='item_advice', anchor_item_ids=['boots'],
                             pending_field='anchor_description_conflict')
    color = _constraint('紫色', ['purple', '紫色'])
    function = _constraint('防水', ['waterproof'])
    route = build_task_route(TaskType.ITEM_ADVICE, extracted={'item_constraints': [color, function]})
    task = TaskExecutionInput(user_id='u', request='这双别换掉就行。', item_id='boots')
    wardrobe = _environment().wardrobe_items
    _resolve_anchor_confirmation(task.model_copy(update={'request': '想穿去约会'}), state, route, wardrobe)
    assert route.extracted['item_constraints'] == [color, function]
    _resolve_anchor_confirmation(task, state, route, wardrobe)
    assert route.extracted['item_constraints'] == [function]


def test_conflicting_selected_item_requires_confirmation(db_dsn):
    initialize_database(db_dsn)
    env = _environment()
    with database_session(db_dsn) as connection:
        upsert_items(connection, env.wardrobe_items, "test-item-conflict")
        add_items(connection, "u", [item.item_id for item in env.wardrobe_items])
    llm = FakeLlm([{
        "task_type": "item_advice", "goal": "围绕训练鞋搭配",
        "item_constraints": [_constraint("训练鞋", ["training", "训练鞋"])],
    }])
    workflow = MultiTaskWorkflow(database_path=db_dsn, knowledge_root=Path("knowledge"),
        llm_client=llm, semantic_router=LlmTaskRouter(llm))
    payload = workflow.execute(TaskExecutionInput(user_id="u", request="这双训练鞋怎么穿", item_id="boots"))
    assert payload["status"] == "needs_clarification"
    assert payload["result"]["anchor_item"]["item_id"] == "boots"
    assert "重新选" in payload["result"]["clarification_question"]


def test_item_advice_missing_function_finishes_with_semantic_closing_not_clarification(db_dsn):
    initialize_database(db_dsn)
    env = _environment()
    with database_session(db_dsn) as connection:
        upsert_items(connection, env.wardrobe_items, "test-item-function")
        add_items(connection, "u", [item.item_id for item in env.wardrobe_items])
    request = "围绕这件上衣造型，必须有力量训练鞋"
    constraint = _constraint("力量训练鞋", ["training", "weightlifting", "训练鞋"])
    llm = FakeLlm([
        {"task_type": "item_advice", "goal": "指定上衣配训练鞋", "item_constraints": [constraint]},
        {"user_intent": {"message": request, "goal": "指定上衣配训练鞋", "requirements": ["训练鞋"]},
         "status": "completed", "summary": "模型试图把不足衣柜说成已完成", "result": {}},
        {"evidence": []},
    ])
    workflow = MultiTaskWorkflow(database_path=db_dsn, knowledge_root=Path("knowledge"), llm_client=llm,
        semantic_router=LlmTaskRouter(llm))
    payload = workflow.execute(TaskExecutionInput(user_id="u", request=request, item_id="top"))
    assert payload["status"] == "infeasible"
    assert payload["result"]["sample_outfits"] == []
    assert "训练鞋" in payload["result"]["summary"]
    assert not payload["result"]["clarification_question"]
    assert payload["semantic_intent"]["goal"] == "指定上衣配训练鞋"
    assert "【用户明确约束（LLM 语义解析）】" in llm.calls[1]["user"]
    assert len([call for call in llm.calls if "user_intent" in call["json_schema"].get("properties", {})]) == 1


@pytest.mark.parametrize("outfit", [None, {"item_ids": ["top", "bottom", "heel"], "items": "malformed"}])
def test_modify_final_boundary_rejects_missing_or_broken_evidence(outfit):
    env = _environment()
    workflow = object.__new__(MultiTaskWorkflow)
    alternative, reason = workflow._harness_modify_alternative(
        TaskExecutionInput(user_id="u", request="把鞋换为 Wellington boots"),
        {"item_ids": ["top", "bottom", "boots"]},
        {"semantic_item_constraints": [_constraint()], "candidates": [{
            "item_ids": ["top", "bottom", "heel"], "outfit": outfit, "status": "DEGRADED_ACCEPTED"}]},
        {item.item_id: item.item_type for item in env.wardrobe_items},
    )
    assert alternative is None and reason == "explicit_requirement_violation"


def test_subgraph_state_channels_preserve_semantic_constraints():
    from styleforge.agentic.agents.extension.graph import ExtensionState
    from styleforge.agentic.agents.research.graph import ResearchState
    from styleforge.agentic.agents.stylist.graph import StylistState

    for state_type in (ExtensionState, ResearchState, StylistState):
        assert "semantic_required_slots" in state_type.__annotations__
        assert "semantic_item_constraints" in state_type.__annotations__
        assert "semantic_fit_goals" in state_type.__annotations__
