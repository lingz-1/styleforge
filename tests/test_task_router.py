from __future__ import annotations

import pytest

from styleforge.orchestration.task_router import TaskType, build_task_route
from styleforge.orchestration.semantic_router import LlmTaskRouter
from styleforge.models.task import TaskExecutionInput
from styleforge.models.task_session import TaskSessionState
from styleforge.workflow.task_workflow import (
    MultiTaskWorkflow,
    _constraint_supersession_slots,
    _explicit_outfit_count,
    _resume_route,
    _restore_task_input_from_state,
    _targets_all_current_candidates,
    is_contextual_task_resume,
    is_active_task_continuation,
    is_locked_outfit_slot_adjustment,
)
from tests.llm.fake_llm import FakeLlm
from styleforge.llm.client import LlmCallDiagnostics, LlmInvalidJson


def _task_context(
    task_type: str,
    *,
    spec: dict | None = None,
    extracted: dict | None = None,
    pending: bool = False,
    current_item_ids: list[str] | None = None,
) -> dict:
    return {
        "current_item_ids": list(current_item_ids or []),
        "active_task_state": {
            "schema_version": "styleforge.task-session.v2",
            "version": 1,
            "task_type": task_type,
            "phase": "need_user" if pending else "completed",
            "task_spec": dict(spec or {"task_type": task_type}),
            "extracted": dict(extracted or {}),
            "current_item_ids": list(current_item_ids or []),
        },
    }


def test_llm_semantic_router_is_the_structured_production_router() -> None:
    llm = FakeLlm(
        [
            {
                "task_type": "wardrobe_gap",
                "confidence": 0.97,
                "reason": "用户询问衣橱缺少的类别",
                "target_slot": "",
            }
        ]
    )
    outcome = LlmTaskRouter(llm).route(
        "分析我的衣橱还缺什么",
        has_session_outfit=True,
    )

    assert outcome.route.task_type is TaskType.WARDROBE_GAP
    assert outcome.route.reason.startswith("llm_semantic_route:")
    assert llm.call_count == 1
    assert "STYLEFORGE_USER_REQUEST" in llm.calls[0]["user"]
    assert llm.calls[0]["temperature"] == 0.0
    assert "增加主题亮点" in llm.calls[0]["system"]
    assert "才选 outfit_recommend" in llm.calls[0]["system"]
    assert "即将参加的活动" in llm.calls[0]["system"]
    assert "信息是否充分" in llm.calls[0]["system"]
    assert "只指定衣橱中的一个品类或候选池" in llm.calls[0]["system"]
    assert "low heel/block heel/flat 只证明跟型" in llm.calls[0]["system"]
    assert "comfort/cushion/support/padded/insole" in llm.calls[0]["system"]
    fit_goal_schema = llm.calls[0]["json_schema"]["anyOf"][0]["properties"]["fit_goals"]["items"]
    assert "capability" in fit_goal_schema["required"]
    assert "warmth" in fit_goal_schema["properties"]["capability"]["enum"]


def test_llm_semantic_router_accepts_provider_minimal_enum_response() -> None:
    llm = FakeLlm([{"task_type": "wardrobe_compatibility"}])

    outcome = LlmTaskRouter(llm).route(
        "这件新品适合我的衣橱吗",
        has_candidate_item=True,
    )

    assert outcome.route.task_type is TaskType.WARDROBE_COMPATIBILITY
    assert outcome.route.confidence == 0.75
    assert outcome.route.reason == "llm_semantic_route:provider_classification"


def test_explicit_ui_task_type_is_authoritative_over_provider_classification() -> None:
    llm = FakeLlm(
        [
            {
                "task_type": "item_advice",
                "goal": "围绕黑色西装外套完成正式搭配",
                "required_slots": ["top", "bottom", "footwear", "outerwear"],
            }
        ]
    )

    outcome = LlmTaskRouter(llm).route(
        "使用黑色西装外套，搭配上衣、下装和鞋。",
        requested_task_type=TaskType.OUTFIT_RECOMMEND,
    )

    assert outcome.route.task_type is TaskType.OUTFIT_RECOMMEND
    assert outcome.route.subgraph == "outfit_recommend_subgraph"
    assert outcome.route.confidence == 1.0
    assert outcome.route.reason == "llm_semantic_route:explicit_ui_task_type"
    assert outcome.route.extracted["task_spec"]["task_type"] == "outfit_recommend"
    assert outcome.route.extracted["required_slots"] == [
        "top",
        "bottom",
        "footwear",
        "outerwear",
    ]
    assert llm.call_count == 1


def test_style_formula_uses_hybrid_contract_route() -> None:
    llm = FakeLlm([{"task_type": "outfit_recommend", "goal": "生成哥特风完整造型"}])

    outcome = LlmTaskRouter(llm).route("给我一套哥特风的完整公式")

    assert outcome.route.task_type is TaskType.STYLE_ADVICE
    assert outcome.route.reason == "hybrid_route:style_formula_contract"
    assert outcome.route.extracted["task_spec"]["task_type"] == "style_advice"


def test_named_aesthetic_style_uses_style_advice_even_for_executable_look() -> None:
    llm = FakeLlm([{"task_type": "outfit_recommend", "goal": "生成极简风造型"}])

    outcome = LlmTaskRouter(llm).route("看展聚会想换个感觉，试试极简风。")

    assert outcome.route.task_type is TaskType.STYLE_ADVICE
    assert outcome.route.reason == "hybrid_route:aesthetic_style_contract"
    assert outcome.route.extracted["task_spec"]["task_type"] == "style_advice"


def test_global_preserve_and_replace_conflict_forces_clarification() -> None:
    llm = FakeLlm([{
        "task_type": "outfit_modify",
        "goal": "替换鞋",
        "target_slot": "footwear",
    }])

    outcome = LlmTaskRouter(llm).route("所有单品原样保留，但把鞋换掉")

    assert outcome.route.task_type is TaskType.OUTFIT_MODIFY
    assert outcome.route.extracted["needs_clarification"] is True
    assert "同时" in outcome.route.extracted["clarification_question"]


@pytest.mark.parametrize(
    "user_text",
    [
        "整套都别动，只把外套换掉。",
        "一件都不要换，但鞋我不喜欢，换一下。",
    ],
)
def test_natural_global_preserve_conflicts_force_clarification(user_text: str) -> None:
    outcome = LlmTaskRouter(FakeLlm([{
        "task_type": "outfit_modify",
        "goal": "修改已有搭配",
        "target_slot": "footwear" if "鞋" in user_text else "outerwear",
    }])).route(user_text, requested_task_type=TaskType.OUTFIT_MODIFY)

    assert outcome.route.extracted["needs_clarification"] is True
    assert any(
        row["code"] == "global_preserve_replace_conflict"
        for row in outcome.route.extracted["semantic_metadata_warnings"]
    )


def test_continuous_stages_are_reviewed_individually():
    from styleforge.agentic.outfit_review import review_requirements
    from styleforge.orchestration.scenario_stages import scene_list
    request = "健身后见朋友，不想带整套衣服"
    assert scene_list(request, ["健身后见朋友"]) == ["健身", "见朋友"]
    assert review_requirements({"request": request}) == [request, "健身", "见朋友"]
    assert scene_list("婚礼或约会", ["婚礼", "约会"]) == ["婚礼", "约会"]
    assert scene_list("不是健身后见朋友", []) == []


def test_do_not_reconfirm_an_explicit_edit_exception():
    route = LlmTaskRouter(FakeLlm([{
        "task_type": "outfit_modify", "goal": "换鞋", "target_slot": "footwear",
        "needs_clarification": True, "clarification_question": "是否保留其他单品只换鞋？",
    }])).route("其余不动，只换鞋。", has_session_outfit=True).route
    assert not route.extracted.get("needs_clarification")


def test_scoped_edit_keeps_missing_context_questions():
    for present, question in [(False, "是否保留其他单品只换鞋？"), (True, "只换鞋的话，想换成哪双？")]:
        route = LlmTaskRouter(FakeLlm([{
            "task_type": "outfit_modify", "goal": "换鞋", "target_slot": "footwear",
            "needs_clarification": True, "clarification_question": question,
        }])).route("其余不动，只换鞋。", has_session_outfit=present).route
        assert route.extracted["clarification_question"] == question


def test_general_preservation_allows_specific_edit():
    route = LlmTaskRouter(FakeLlm([{
        "task_type": "outfit_modify", "goal": "只换鞋", "target_slot": "footwear",
    }])).route("保持原样就行，不过把鞋换了。").route
    assert not route.extracted.get("needs_clarification")
    assert route.extracted["target_slot"] == "footwear"


def test_style_reference_is_not_a_required_anchor():
    route = LlmTaskRouter(FakeLlm([{
        "task_type": "item_advice", "goal": "借鉴风格",
    }])).route("能按这件的感觉来搭，但别真的把它穿进去吗？", has_anchor_item=True).route
    assert route.task_type == TaskType.STYLE_ADVICE
    assert route.extracted["style_reference_only"]


def test_complete_outfit_without_shoes_forces_clarification() -> None:
    outcome = LlmTaskRouter(FakeLlm([{
        "task_type": "outfit_recommend",
        "goal": "生成完整造型",
    }])).route(
        "鞋先别给我配，但最后还是按完整造型出。",
        requested_task_type=TaskType.OUTFIT_RECOMMEND,
    )

    assert outcome.route.extracted["needs_clarification"] is True
    assert "省略鞋" in outcome.route.extracted["clarification_question"]


def test_compatibility_without_inventory_inspection_forces_clarification() -> None:
    outcome = LlmTaskRouter(FakeLlm([{
        "task_type": "wardrobe_compatibility",
        "goal": "判断候选商品与衣橱兼容性",
    }])).route(
        "别看我的衣柜，直接告诉我它和现有衣服配不配。",
        requested_task_type=TaskType.WARDROBE_COMPATIBILITY,
        has_candidate_item=True,
    )

    assert outcome.route.extracted["needs_clarification"] is True
    assert "无法判断" in outcome.route.extracted["clarification_question"]
    assert any(
        row["code"] == "compatibility_without_inventory_conflict"
        for row in outcome.route.extracted["semantic_metadata_warnings"]
    )


def test_selected_anchor_exclusion_forces_clarification() -> None:
    outcome = LlmTaskRouter(FakeLlm([{
        "task_type": "item_advice",
        "goal": "围绕选中单品搭配",
    }])).route(
        "还是以这件为主，不过最后不要用它。",
        has_anchor_item=True,
        requested_task_type=TaskType.ITEM_ADVICE,
    )

    assert outcome.route.extracted["needs_clarification"] is True
    assert "只参考它的风格" in outcome.route.extracted["clarification_question"]


def test_unnamed_style_element_rejection_forces_clarification() -> None:
    outcome = LlmTaskRouter(FakeLlm([{
        "task_type": "style_advice",
        "goal": "搭配经典风",
    }])).route(
        "但我不喜欢经典风常见的那些元素，都不用还能搭出这个感觉吗？",
        requested_task_type=TaskType.STYLE_ADVICE,
    )

    assert outcome.route.extracted["needs_clarification"] is True
    assert "具体说明" in outcome.route.extracted["clarification_question"]
    assert "看不出原来的风格" in outcome.route.extracted["clarification_question"]


def test_definite_gap_without_inventory_forces_clarification() -> None:
    outcome = LlmTaskRouter(FakeLlm([{
        "task_type": "wardrobe_gap",
        "goal": "判断衣橱缺口",
    }])).route(
        "不用看我的衣柜，直接说我肯定缺什么。",
        requested_task_type=TaskType.WARDROBE_GAP,
    )

    assert outcome.route.extracted["needs_clarification"] is True
    assert "通用清单" in outcome.route.extracted["clarification_question"]


def test_explicit_resume_pins_the_persisted_task_type() -> None:
    class CapturingRouter:
        requested = None

        def route(self, *args, **kwargs):
            self.requested = kwargs.get("requested_task_type")
            return LlmTaskRouter(FakeLlm([{"task_type": "outfit_modify"}])).route(
                args[0], requested_task_type=self.requested,
            )

    workflow = MultiTaskWorkflow.__new__(MultiTaskWorkflow)
    workflow.semantic_router = CapturingRouter()
    workflow.agent_model_call_timeout_seconds = 5
    workflow.agent_model_call_limit = 9

    route, _ = workflow._route_with_session_and_usage(
        TaskExecutionInput(user_id="u", request="继续完成那三套，需求不变"),
        _task_context("item_advice"),
    )

    assert workflow.semantic_router.requested is TaskType.ITEM_ADVICE
    assert route.task_type is TaskType.ITEM_ADVICE
    assert route.reason == "hybrid_route:session_task_resume"


def test_natural_resume_phrases_pin_completed_task_type() -> None:
    class CapturingRouter:
        requested = None

        def route(self, *args, **kwargs):
            self.requested = kwargs.get("requested_task_type")
            return LlmTaskRouter(FakeLlm([{"task_type": "outfit_modify"}])).route(
                args[0], requested_task_type=self.requested,
            )

    for request, task_type in (
        ("接着来，周末那套还没说完。", TaskType.ITEM_ADVICE),
        ("继续看那个包，按通勤和周末算。", TaskType.WARDROBE_COMPATIBILITY),
        ("接着改裤子，鞋别动。", TaskType.OUTFIT_MODIFY),
    ):
        workflow = MultiTaskWorkflow.__new__(MultiTaskWorkflow)
        workflow.semantic_router = CapturingRouter()
        workflow.agent_model_call_timeout_seconds = 5
        workflow.agent_model_call_limit = 9
        route, _ = workflow._route_with_session_and_usage(
            TaskExecutionInput(user_id="u", request=request),
            _task_context(task_type.value),
        )
        assert route.task_type is task_type
        assert route.reason == "hybrid_route:session_task_resume"


def test_contextual_evidence_reply_pins_active_task_without_magic_words() -> None:
    class CapturingRouter:
        requested = None

        def route(self, *args, **kwargs):
            self.requested = kwargs.get("requested_task_type")
            return LlmTaskRouter(FakeLlm([{"task_type": "wardrobe_compatibility"}])).route(
                args[0], requested_task_type=self.requested,
            )

    workflow = MultiTaskWorkflow.__new__(MultiTaskWorkflow)
    workflow.semantic_router = CapturingRouter()
    workflow.agent_model_call_timeout_seconds = 5
    workflow.agent_model_call_limit = 9
    request = "那几张标签拍糊了，我也记不清面料，先按看得出来的部分算吧。"

    route, _ = workflow._route_with_session_and_usage(
        TaskExecutionInput(user_id="u", request=request),
        _task_context("wardrobe_gap"),
    )

    assert is_contextual_task_resume(request)
    assert workflow.semantic_router.requested is TaskType.WARDROBE_GAP
    assert route.task_type is TaskType.WARDROBE_GAP
    assert route.reason == "hybrid_route:session_task_resume"


def test_contextual_detector_releases_explicit_fresh_task() -> None:
    assert not is_contextual_task_resume("那些先放着，另外帮我搭一套面试穿的。")


def test_task_state_restores_item_anchor_for_natural_follow_up() -> None:
    task_input = TaskExecutionInput(
        user_id="u", request="再给一套晚上吃饭能穿的。"
    )
    state = TaskSessionState(
        task_type="item_advice",
        phase="completed",
        anchor_item_ids=["anchor-1"],
    )

    restored = _restore_task_input_from_state(task_input, state)

    assert restored.item_id == "anchor-1"
    assert restored.selected_item_id == "anchor-1"


def test_task_state_does_not_restore_rejected_item_anchor() -> None:
    task_input = TaskExecutionInput(
        user_id="u", request="那换双平底鞋吧，别用这双了。"
    )
    state = TaskSessionState(
        task_type="item_advice",
        phase="completed",
        anchor_item_ids=["high-heel"],
    )

    restored = _restore_task_input_from_state(task_input, state)

    assert restored.item_id == ""
    assert restored.selected_item_id == ""


def test_modify_all_candidates_keeps_batch_target_instead_of_hydrating_first() -> None:
    task_input = TaskExecutionInput(
        user_id="u", request="刚才那三套都把鞋换成黑色乐福鞋。"
    )
    state = TaskSessionState(
        task_type="outfit_modify",
        phase="completed",
        current_outfit_id="outfit-1",
        current_item_ids=["top-1", "shoe-1"],
        current_candidates=[
            {"outfit_id": "outfit-1", "item_ids": ["top-1", "shoe-1"]},
            {"outfit_id": "outfit-2", "item_ids": ["top-2", "shoe-2"]},
            {"outfit_id": "outfit-3", "item_ids": ["top-3", "shoe-3"]},
        ],
    )

    restored = _restore_task_input_from_state(task_input, state)

    assert _targets_all_current_candidates(task_input.request)
    assert restored.current_outfit_id == ""
    assert restored.current_item_ids == []


def test_explicit_new_requirement_supersedes_same_slot_constraints() -> None:
    current = {
        "target_slot": "footwear",
        "item_constraints": [{"slot": "footwear", "include_any": ["black formal"]}],
    }

    assert _constraint_supersession_slots(
        "那还是按公司的要求来吧，白球鞋下次再穿。", current
    ) == {"footwear"}


def test_authority_choice_supersedes_prior_same_slot_conflict() -> None:
    current = {
        "target_slot": "footwear",
        "item_constraints": [{
            "slot": "footwear",
            "include_any": ["black", "黑"],
        }],
    }

    assert _constraint_supersession_slots(
        "按学校要求来，换黑色的。", current
    ) == {"footwear"}


def test_resume_route_drops_superseded_same_slot_constraint() -> None:
    request = "那还是按公司的要求来吧，白球鞋下次再穿。"
    current = LlmTaskRouter(FakeLlm([{
        "task_type": "outfit_recommend",
        "goal": "遵守公司着装要求",
        "item_constraints": [{
            "slot": "footwear",
            "source_text": "白球鞋下次再穿",
            "include_any": [],
            "exclude_any": ["white sneaker", "白球鞋"],
        }],
    }])).route(request).route
    context = _task_context(
        "outfit_recommend",
        spec={"task_type": "outfit_recommend", "request": "我想穿白球鞋。"},
        extracted={
            "item_constraints": [{
                "slot": "footwear",
                "source_text": "白球鞋",
                "include_any": ["white sneaker", "白球鞋"],
                "exclude_any": [],
            }],
        },
    )

    resumed = _resume_route(current, context, request)

    constraints = resumed.extracted["item_constraints"]
    assert len(constraints) == 1
    assert constraints[0]["exclude_any"] == ["white sneaker", "白球鞋"]
    assert constraints[0]["include_any"] == []


def test_resume_route_dedupes_same_fit_goal_by_stricter_evidence_basis() -> None:
    request = "接着往下说。"
    current = build_task_route(
        TaskType.OUTFIT_RECOMMEND,
        extracted={"fit_goals": [{
            "slot": "footwear",
            "source_text": "走十五分钟去坐地铁",
            "goal": "适合连续步行十五分钟",
            "capability": "comfort",
            "evidence_basis": "visible_assessment",
            "priority": "required",
        }],
        "task_spec": {
            "task_type": "outfit_recommend",
            "request": request,
            "goal": "继续完成通勤搭配",
        }},
    )
    context = _task_context(
        "outfit_recommend",
        spec={
            "task_type": "outfit_recommend",
            "request": "我还得走十五分钟去坐地铁。",
        },
        extracted={
            "fit_goals": [{
                "slot": "footwear",
                "source_text": "走十五分钟去坐地铁",
                "goal": "适合连续步行十五分钟",
                "capability": "comfort",
                "evidence_basis": "product_verification",
                "priority": "required",
            }],
        },
    )

    resumed = _resume_route(current, context, request)

    goals = resumed.extracted["fit_goals"]
    assert len(goals) == 1
    assert goals[0]["evidence_basis"] == "product_verification"


@pytest.mark.parametrize(
    ("task_type", "message"),
    [
        ("style_advice", "平时上班也想穿，周末去吃饭也能用。"),
        ("style_advice", "红绿都可以，但别像圣诞树。"),
        ("item_advice", "再给一套晚上吃饭能穿的。"),
        ("wardrobe_compatibility", "页面只写了鞋面材质，里面暖不暖没说。"),
        ("wardrobe_gap", "先别给我列一长串，最影响搭配的先说。"),
    ],
)
def test_active_task_owns_natural_follow_up(task_type: str, message: str) -> None:
    assert is_active_task_continuation(message, task_type)


def test_active_task_releases_clear_fresh_scene() -> None:
    assert not is_active_task_continuation(
        "明天面试穿什么？", "style_advice"
    )


def test_recommended_outfit_adjustment_transitions_to_modify() -> None:
    assert not is_active_task_continuation(
        "鞋别用棕色的，配饰可以加一点。",
        "outfit_recommend",
        has_session_outfit=True,
    )


def test_locked_outfit_single_slot_conflict_forces_modify_route() -> None:
    class CapturingRouter:
        requested = None

        def route(self, *args, **kwargs):
            self.requested = kwargs.get("requested_task_type")
            return LlmTaskRouter(FakeLlm([{"task_type": "style_advice"}])).route(
                args[0], requested_task_type=self.requested,
            )

    workflow = MultiTaskWorkflow.__new__(MultiTaskWorkflow)
    workflow.semantic_router = CapturingRouter()
    workflow.agent_model_call_timeout_seconds = 5
    workflow.agent_model_call_limit = 9
    request = "我妈非让我穿白鞋，学校通知又要求黑色皮鞋，其他衣服都定了，鞋这块怎么办？"

    route, _ = workflow._route_with_session_and_usage(
        TaskExecutionInput(
            user_id="u",
            request=request,
            current_outfit_id="outfit-1",
            current_item_ids=["top-1", "shoe-1"],
        ),
        None,
    )

    assert is_locked_outfit_slot_adjustment(request)
    assert workflow.semantic_router.requested is TaskType.OUTFIT_MODIFY
    assert route.task_type is TaskType.OUTFIT_MODIFY
    assert route.reason == "hybrid_route:locked_outfit_slot_adjustment"


def test_explicit_resume_restores_original_scenarios_and_constraints() -> None:
    original = LlmTaskRouter(FakeLlm([{
        "task_type": "item_advice",
        "goal": "围绕藏蓝蕾丝连衣裙完成三个指定场景造型",
        "scenarios": ["婚礼", "正式晚餐", "公司活动"],
        "required_slots": ["one_piece", "footwear"],
    }])).route("围绕藏蓝蕾丝连衣裙做三套，分别适合婚礼、正式晚餐和公司活动。")

    class ResumeRouter:
        def route(self, *args, **kwargs):
            return LlmTaskRouter(FakeLlm([{
                "task_type": "item_advice",
                "goal": "继续完成三套造型",
                "required_slots": ["one_piece"],
            }])).route(args[0], requested_task_type=kwargs.get("requested_task_type"))

    workflow = MultiTaskWorkflow.__new__(MultiTaskWorkflow)
    workflow.semantic_router = ResumeRouter()
    workflow.agent_model_call_timeout_seconds = 5
    workflow.agent_model_call_limit = 9
    original_extracted = original.route.extracted
    route, _ = workflow._route_with_session_and_usage(
        TaskExecutionInput(user_id="u", request="继续完成那三套，藏蓝蕾丝连衣裙仍然必须保留。"),
        _task_context(
            "item_advice",
            spec=original_extracted["task_spec"],
            extracted=original_extracted,
        ),
    )

    assert route.extracted["scenarios"] == ["婚礼", "正式晚餐", "公司活动"]
    assert route.extracted["required_slots"] == ["one_piece", "footwear"]
    assert route.extracted["task_spec"]["scenarios"] == ["婚礼", "正式晚餐", "公司活动"]
    assert route.extracted["task_spec"]["request"].startswith("围绕藏蓝蕾丝连衣裙做三套")
    assert route.reason == "hybrid_route:session_task_resume"


def test_pending_clarification_answer_resumes_frozen_style_task() -> None:
    original = LlmTaskRouter(FakeLlm([{
        "task_type": "style_advice",
        "goal": "完成日常港风复古搭配",
        "needs_clarification": True,
        "clarification_question": "用于什么场合，是否需要久走？",
    }])).route("结合我的衣服搭一套日常港风复古。")

    class CapturingRouter:
        requested = None

        def route(self, *args, **kwargs):
            self.requested = kwargs.get("requested_task_type")
            return LlmTaskRouter(FakeLlm([{
                "task_type": "outfit_recommend",
                "goal": "处理用户补充",
                "needs_clarification": True,
                "clarification_question": "请重新说明需要哪种风格。",
            }])).route(args[0], requested_task_type=self.requested)

    workflow = MultiTaskWorkflow.__new__(MultiTaskWorkflow)
    workflow.semantic_router = CapturingRouter()
    workflow.agent_model_call_timeout_seconds = 5
    workflow.agent_model_call_limit = 9
    route, _ = workflow._route_with_session_and_usage(
        TaskExecutionInput(
            user_id="u",
            request="补充一下：周末约会，需要走动，不穿高跟鞋。",
        ),
        _task_context(
            "style_advice",
            spec=original.route.extracted["task_spec"],
            extracted=original.route.extracted,
            pending=True,
        ),
    )

    assert workflow.semantic_router.requested is TaskType.STYLE_ADVICE
    assert route.task_type is TaskType.STYLE_ADVICE
    assert route.reason == "hybrid_route:session_task_resume"
    assert "本轮补充：补充一下：周末约会" in route.extracted["task_spec"]["request"]
    assert "needs_clarification" not in route.extracted
    assert "clarification_question" not in route.extracted


def test_pending_clarification_does_not_capture_explicit_task_switch() -> None:
    class CapturingRouter:
        requested = "unset"

        def route(self, *args, **kwargs):
            self.requested = kwargs.get("requested_task_type")
            return LlmTaskRouter(FakeLlm([{"task_type": "wardrobe_gap"}])).route(
                args[0], requested_task_type=self.requested,
            )

    workflow = MultiTaskWorkflow.__new__(MultiTaskWorkflow)
    workflow.semantic_router = CapturingRouter()
    workflow.agent_model_call_timeout_seconds = 5
    workflow.agent_model_call_limit = 9
    route, _ = workflow._route_with_session_and_usage(
        TaskExecutionInput(user_id="u", request="不用了，另外帮我分析衣橱缺口。"),
        _task_context("style_advice", pending=True),
    )

    assert workflow.semantic_router.requested is None
    assert route.task_type is TaskType.WARDROBE_GAP


def test_explicit_outfit_count_only_reads_look_quantity() -> None:
    assert _explicit_outfit_count("继续完成那三套") == 3
    assert _explicit_outfit_count("继续刚才的任务，需求没有变化") is None
    assert _explicit_outfit_count("明早八点继续") is None


def test_failed_semantic_route_preserves_usage_without_rule_fallback():
    error = LlmInvalidJson("Invalid object", diagnostics=LlmCallDiagnostics(
        model="test", prompt_version="", latency_ms=100, prompt_tokens=33,
        completion_tokens=21, retries=2, provider_attempts=3,
    ))

    class FailingRouter:
        def route(self, *args, **kwargs):
            raise error

    workflow = MultiTaskWorkflow.__new__(MultiTaskWorkflow)
    workflow.semantic_router = FailingRouter()
    workflow.agent_model_call_timeout_seconds = 5
    with pytest.raises(LlmInvalidJson) as raised:
        workflow._route_with_session_and_usage(
            TaskExecutionInput(user_id="u", request="只换鞋"), None,
        )
    assert raised.value is error
    assert error.llm_usage["logical_calls"] == 1
    assert error.llm_usage["provider_attempts"] == 3
    assert error.llm_usage["total_tokens"] == 54
    assert error.llm_usage["by_agent"] == {"semantic_router": 1}


def test_llm_semantic_router_accepts_provider_type_alias() -> None:
    llm = FakeLlm([{"type": "wardrobe_compatibility"}])

    outcome = LlmTaskRouter(llm).route(
        "候选白衬衫能否补足我的衣橱",
        has_candidate_item=True,
    )

    assert outcome.route.task_type is TaskType.WARDROBE_COMPATIBILITY
    assert outcome.route.confidence == 0.75


def test_semantic_scenarios_are_extracted_once_and_grounded_in_original_request():
    llm = FakeLlm([{"task_type": "wardrobe_compatibility", "scenarios": ["音乐会", "展览"]}])
    outcome = LlmTaskRouter(llm).route("适合参加音乐会和展览吗")
    assert outcome.route.extracted["scenarios"] == ["音乐会", "展览"]
    assert llm.call_count == 1
    ignored = LlmTaskRouter(FakeLlm([{"task_type": "wardrobe_compatibility", "scenarios": ["婚礼"]}])).route(
        "适合音乐会吗")
    assert "scenarios" not in ignored.route.extracted
    assert ignored.route.extracted["semantic_metadata_warnings"][0]["count"] == 1


def test_llm_semantic_router_surfaces_explicit_information_gap() -> None:
    llm = FakeLlm(
        [
            {
                "task_type": "outfit_recommend",
                "confidence": 0.98,
                "reason": "具体活动穿搭但活动性质不明",
                "needs_clarification": True,
                "clarification_question": "Velnor 是什么类型的活动，有着装要求吗？",
            }
        ]
    )

    outcome = LlmTaskRouter(llm).route(
        "下个月去一个叫 Velnor 的活动，该怎么穿？先判断信息是否足够。"
    )

    assert outcome.route.task_type is TaskType.OUTFIT_RECOMMEND
    assert outcome.route.extracted["needs_clarification"] is True
    assert "Velnor" in outcome.route.extracted["clarification_question"]


def test_generic_outing_requires_one_schedule_clarification() -> None:
    llm = FakeLlm([{
        "task_type": "outfit_recommend",
        "goal": "为周末逛街生成几套搭配",
        "needs_clarification": False,
    }])

    outcome = LlmTaskRouter(llm).route("周末想出去逛逛，帮我搭几套吧。")

    assert outcome.route.extracted["needs_clarification"] is True
    assert "其他安排" in outcome.route.extracted["clarification_question"]
    warnings = outcome.route.extracted["semantic_metadata_warnings"]
    assert warnings[-1]["code"] == "generic_outing_requires_schedule_clarification"


def test_authority_footwear_conflict_requires_clarification() -> None:
    llm = FakeLlm([{
        "task_type": "outfit_recommend",
        "goal": "处理公司着装",
        "item_constraints": [{
            "slot": "footwear",
            "source_text": "球鞋",
            "include_any": ["sneaker"],
            "exclude_any": [],
        }],
        "needs_clarification": False,
    }])

    outcome = LlmTaskRouter(llm).route(
        "我想穿白球鞋，但公司邮件写着必须穿黑色正装鞋，怎么办？"
    )

    assert outcome.route.extracted["needs_clarification"] is True
    assert "公司要求" in outcome.route.extracted["clarification_question"]
    assert outcome.route.extracted["semantic_metadata_warnings"][-1]["code"] == (
        "explicit_footwear_authority_conflict"
    )


def test_semantic_router_receives_prior_request_for_follow_up_sufficiency() -> None:
    llm = FakeLlm([{
        "task_type": "outfit_recommend",
        "goal": "继续完成成都旅行搭配",
        "needs_clarification": False,
    }])

    LlmTaskRouter(llm).route(
        "就一个登机箱，鞋别让我带太多双。",
        requested_task_type=TaskType.OUTFIT_RECOMMEND,
        prior_task_request="月底去成都四天，白天逛街，晚上可能去酒吧。",
    )

    assert "月底去成都四天" in llm.calls[0]["user"]
    assert "不得重复追问" in llm.calls[0]["system"]


def test_semantic_router_accepts_constraint_grounded_in_prior_request() -> None:
    llm = FakeLlm([{
        "task_type": "outfit_recommend",
        "goal": "按公司要求继续完成搭配",
        "item_constraints": [{
            "slot": "footwear",
            "source_text": "黑色正装鞋",
            "include_any": ["black dress shoes"],
            "exclude_any": [],
        }],
    }])

    outcome = LlmTaskRouter(llm).route(
        "那还是按公司要求来吧。",
        requested_task_type=TaskType.OUTFIT_RECOMMEND,
        prior_task_request="公司要求必须穿黑色正装鞋。",
    )

    assert outcome.route.extracted["item_constraints"][0]["source_text"] == "黑色正装鞋"


def test_specific_outing_does_not_trigger_generic_schedule_clarification() -> None:
    llm = FakeLlm([{
        "task_type": "outfit_recommend",
        "goal": "为看展后晚餐生成搭配",
        "scenarios": ["看展", "晚餐"],
    }])

    outcome = LlmTaskRouter(llm).route("周末看展后直接晚餐，帮我搭几套吧。")

    assert "needs_clarification" not in outcome.route.extracted
