from __future__ import annotations

from types import SimpleNamespace

import pytest

from evals.benchmark_v1.pilot.oracle_grader import _response_presence_grade
from evals.benchmark_v1.pilot.wardrobe_policy import (
    EvalMultiTaskWorkflow,
    should_deny_wardrobe_read,
)
from styleforge.models.task import TaskExecutionInput
from styleforge.models.task_session import TaskPhase, TaskSessionState, reduce_task_session
from styleforge.orchestration.semantic_router import LlmTaskRouter
from styleforge.orchestration.task_router import TaskType, build_task_route
from styleforge.services.dialogue_policy import (
    is_anchor_keep_instruction,
    is_regenerate_outfit_request,
    is_targeted_outfit_modification,
    reset_outfit_bindings,
)
from styleforge.services.chat_service import outfit_context_from_payload
from styleforge.services.outfit_delivery import (
    COLOR_CONFLICT_USAGE,
    annotate_outfit_color_conflicts,
    annotate_result_color_conflicts,
    ensure_unique_outfit_ids,
    filter_deliverable_outfits,
    finalize_batch_reasons,
    finalize_task_result,
    review_text_has_functional_caveat,
)
from styleforge.workflow.task_workflow import (
    MultiTaskWorkflow,
    _restore_task_input_from_state,
    _resume_route,
)
from tests.llm.fake_llm import FakeLlm


@pytest.mark.parametrize("request_text", ["继续", "继续搭", "继续推荐", "再来几套", "再推荐三套", "重新搭两套"])
def test_generic_continue_means_new_slate(request_text):
    assert is_regenerate_outfit_request(request_text)
    assert not is_targeted_outfit_modification(request_text)


@pytest.mark.parametrize(
    "request_text", ["换件外套", "更正式一点", "把鞋子换掉", "不想换鞋，只想换上衣"]
)
def test_outfit_specific_feedback_means_modification(request_text):
    assert is_targeted_outfit_modification(request_text)
    assert not is_regenerate_outfit_request(request_text)


@pytest.mark.parametrize(
    "request_text",
    ["我不想带太多，也不想老换衣服。", "外出最好轻便，不要一直换装。", "懒得换衣服，少带些东西。"],
)
def test_wear_preferences_do_not_turn_a_recommendation_into_an_edit(request_text):
    assert not is_targeted_outfit_modification(request_text)


@pytest.mark.parametrize("request_text", ["这件别换掉就行。", "保留这件吧", "还是留着那双吧", "这款就不要换掉了"])
def test_negative_anchor_confirmation_is_not_an_outfit_edit(request_text):
    assert is_anchor_keep_instruction(request_text)
    assert not is_targeted_outfit_modification(request_text)


def test_explicit_resume_is_not_misclassified_as_a_new_targeted_edit():
    assert not is_targeted_outfit_modification("继续改上一套")


def test_explicit_resume_drops_a_stale_clarification_and_keeps_one_brief():
    previous = {
        "fit_goals": [{
            "source_text": "正式一点",
            "goal": "更正式",
            "priority": "required",
            "evidence_basis": "visible_assessment",
            "slot": "outfit",
        }],
    }
    state = TaskSessionState(
        task_type="outfit_modify",
        phase=TaskPhase.COMPLETED,
        task_spec={
            "request": "把裙装改得更正式一点",
            "task_type": "outfit_modify",
            "goal": "换成更正式的搭配",
            "requirements": ["正式一点"],
        },
        extracted=previous,
    )
    route = build_task_route(
        TaskType.OUTFIT_MODIFY,
        extracted={
            "needs_clarification": True,
            "clarification_question": "您想修改哪一套？",
        },
    )
    resumed = _resume_route(
        route,
        {"active_task_state": state.model_dump(mode="json")},
        "继续改上一套",
    )
    assert "needs_clarification" not in resumed.extracted
    assert "clarification_question" not in resumed.extracted
    assert resumed.extracted["task_spec"]["request"] == "把裙装改得更正式一点"
    assert resumed.extracted["fit_goals"] == previous["fit_goals"]


def test_fresh_generation_drops_item_and_outfit_bindings():
    state = TaskSessionState(
        task_type="outfit_recommend",
        phase=TaskPhase.COMPLETED,
        current_outfit_id="look-a",
        current_item_ids=["top-1", "shoe-1"],
        current_candidates=[{"outfit_id": "look-a", "item_ids": ["top-1", "shoe-1"]}],
        task_spec={"request": "明天面试穿什么", "task_type": "outfit_recommend"},
    )
    context = {**state.model_dump(mode="json"), "active_task_state": state.model_dump(mode="json")}
    cleaned = reset_outfit_bindings(context)
    assert cleaned["active_task_state"]["current_outfit_id"] == ""
    assert cleaned["active_task_state"]["current_item_ids"] == []
    assert cleaned["active_task_state"]["current_candidates"] == []
    assert cleaned["active_task_state"]["task_spec"]["request"] == "明天面试穿什么"
    task = TaskExecutionInput(user_id="u", request="继续")
    restored = _restore_task_input_from_state(task, state)
    assert restored.current_outfit_id == "" and restored.current_item_ids == []


def test_targeted_feedback_hydrates_exact_active_outfit():
    state = TaskSessionState(
        task_type="outfit_recommend",
        phase=TaskPhase.COMPLETED,
        current_outfit_id="look-b",
        current_item_ids=["top-2", "bottom-2", "shoe-2"],
        current_candidates=[
            {"outfit_id": "look-a", "item_ids": ["top-1", "bottom-1", "shoe-1"]},
            {"outfit_id": "look-b", "item_ids": ["top-2", "bottom-2", "shoe-2"]},
        ],
    )
    restored = _restore_task_input_from_state(
        TaskExecutionInput(user_id="u", request="换件外套"), state
    )
    assert restored.current_outfit_id == "look-b"
    assert restored.current_item_ids == ["top-2", "bottom-2", "shoe-2"]


def test_generic_continue_forces_recommend_route_even_with_stale_outfit_id():
    class CapturingRouter:
        requested = None

        def route(self, message, **kwargs):
            self.requested = kwargs.get("requested_task_type")
            return LlmTaskRouter(FakeLlm([
                {"task_type": "outfit_recommend", "goal": "重新生成搭配"}
            ])).route(message, requested_task_type=self.requested)

    workflow = object.__new__(MultiTaskWorkflow)
    workflow.semantic_router = CapturingRouter()
    workflow.agent_model_call_timeout_seconds = 5
    workflow.agent_model_call_limit = 9
    route, _ = workflow._route_with_session_and_usage(
        TaskExecutionInput(
            user_id="u",
            request="再来几套",
            current_outfit_id="stale-look",
            item_id="stale-item",
        ),
        None,
    )
    assert workflow.semantic_router.requested.value == "outfit_recommend"
    assert route.task_type.value == "outfit_recommend"


@pytest.mark.parametrize(
    ("active_type", "prior_request", "current_request", "fit_goal"),
    [
        ("outfit_modify", "只换外搭，进室内别太闷。", "继续改上一套。", "室内不闷热"),
        ("item_advice", "这件配什么好？", "这件别换掉就行。", "保留已确认的锚点单品"),
    ],
)
def test_explicit_ui_type_does_not_bypass_same_task_resume(
    active_type, prior_request, current_request, fit_goal
):
    class CapturingRouter:
        requested = None
        prior = None

        def route(self, message, **kwargs):
            self.requested = kwargs.get("requested_task_type")
            self.prior = kwargs.get("prior_task_request")
            return LlmTaskRouter(FakeLlm([
                {"task_type": active_type, "goal": "延续现有目标"}
            ])).route(message, requested_task_type=self.requested)

    state = TaskSessionState(
        task_type=active_type,
        phase=TaskPhase.COMPLETED,
        current_outfit_id="look-active",
        current_item_ids=["top-1", "shoe-1"],
        task_spec={
            "request": prior_request,
            "task_type": active_type,
            "goal": "原有目标",
            "requirements": ["原要求"],
        },
        extracted={
            "fit_goals": [{
                "source_text": fit_goal,
                "goal": fit_goal,
                "priority": "required",
                "evidence_basis": "visible_assessment",
                "slot": "outfit",
            }],
        },
    )
    workflow = object.__new__(MultiTaskWorkflow)
    workflow.semantic_router = CapturingRouter()
    workflow.agent_model_call_timeout_seconds = 5
    workflow.agent_model_call_limit = 9
    route, _ = workflow._route_with_session_and_usage(
        TaskExecutionInput(
            user_id="u",
            request=current_request,
            requested_task_type=TaskType(active_type),
        ),
        {"active_task_state": state.model_dump(mode="json")},
    )
    assert workflow.semantic_router.requested == TaskType(active_type)
    assert workflow.semantic_router.prior == prior_request
    assert route.task_type == TaskType(active_type)
    assert route.reason == "hybrid_route:session_task_resume"
    assert prior_request in route.extracted["task_spec"]["request"]
    assert fit_goal in [row["goal"] for row in route.extracted["fit_goals"]]
    assert not route.extracted.get("needs_clarification")


def test_server_ids_are_unique_and_replace_model_ids():
    outfits = [
        {"outfit_id": "model-a", "item_ids": ["top", "shoe"]},
        {"outfit_id": "model-a", "item_ids": ["top2", "shoe"]},
    ]
    ensure_unique_outfit_ids(outfits, prefix="look", force=True)
    assert len({row["outfit_id"] for row in outfits}) == 2
    assert all(row["outfit_id"].startswith("look-") for row in outfits)


def test_modify_targeting_uses_exact_id_not_array_position():
    workflow = object.__new__(MultiTaskWorkflow)
    context = {
        "active_task_state": {
            "schema_version": "styleforge.task-session.v2",
            "task_type": "outfit_recommend",
            "current_outfit_id": "look-a",
            "current_item_ids": ["top-1", "shoe-1"],
            "current_candidates": [
                {"outfit_id": "look-a", "item_ids": ["top-1", "shoe-1"]},
                {"outfit_id": "look-b", "item_ids": ["top-2", "shoe-2"]},
            ],
        }
    }
    targets = workflow._agentic_targets(
        TaskExecutionInput(user_id="u", request="只换鞋", current_outfit_id="look-b"),
        context,
    )
    assert targets == [{"outfit_id": "look-b", "item_ids": ["top-2", "shoe-2"]}]


def test_modification_session_records_source_and_new_outfit_ids():
    original = TaskSessionState(
        task_type="outfit_recommend",
        phase=TaskPhase.COMPLETED,
        current_outfit_id="look-b",
        current_item_ids=["top-2", "shoe-2"],
    )
    payload = {
        "run_id": "run-modify",
        "task_type": "outfit_modify",
        "status": "completed",
        "route": {"reason": "llm_semantic_route", "extracted": {}},
        "result": {
            "status": "completed",
            "current_outfit_id": "look-new",
            "source_outfit_id": "look-b",
            "alternatives": [{
                "outfit_id": "look-new",
                "source_outfit_id": "look-b",
                "item_ids": ["top-2", "coat-new", "shoe-2"],
                "replaced_item_ids": [],
                "added_item_ids": ["coat-new"],
            }],
            "replaced_item_ids": [],
            "added_item_ids": ["coat-new"],
            "target_slot": "outerwear",
        },
    }
    context = {
        **original.model_dump(mode="json"),
        "active_task_state": original.model_dump(mode="json"),
        **outfit_context_from_payload(payload),
    }
    state = reduce_task_session(context, payload, request="加件外套", fallback_max_results=1)
    assert state.current_outfit_id == "look-new"
    assert state.adjustment_ledger[-1]["outfit_id"] == "look-new"
    assert state.adjustment_ledger[-1]["source_outfit_id"] == "look-b"


def test_unreviewed_and_unsafe_outfits_never_reach_client():
    rows = [
        {"outfit_id": "a", "item_ids": ["top", "shoe"], "review_status": "approved"},
        {"outfit_id": "b", "item_ids": ["top2", "shoe"], "review_status": "unreviewed"},
        {"outfit_id": "c", "item_ids": ["top3", "shoe"], "review_status": "rejected",
         "review_feedback": "配色仍可改善",
         "review_assessment": {"protocol_status": "valid", "constraint_status": "satisfied"}},
        {"outfit_id": "d", "item_ids": ["top4", "shoe"], "review_status": "rejected",
         "review_assessment": {"protocol_status": "valid", "constraint_status": "violated"}},
    ]
    kept = filter_deliverable_outfits(rows)
    assert [row["outfit_id"] for row in kept] == ["a", "c"]
    assert kept[1]["delivery_tier"] == "degraded_usable"
    assert kept[1]["degraded_reason"] == "配色仍可改善"


@pytest.mark.parametrize(
    ("wearability", "reason"),
    [
        (5, "高跟鞋不适合景区长时间散步，外套也没有保暖证据。"),
        (6, "翻盖包与运动裤风格较杂，也不便运动时携带。"),
        (7, "目前无法确认雨天防滑性能。"),
    ],
)
def test_degraded_delivery_does_not_disguise_functional_failures(wearability, reason):
    rows = [{
        "outfit_id": "look-unsafe",
        "review_status": "rejected",
        "acceptance_status": "DEGRADED_ACCEPTED",
        "delivery_tier": "degraded_usable",
        "degraded_reason": reason,
        "dimension_scores": {
            "request_relevance": 8,
            "request_specificity": 8,
            "outfit_coordination": 8,
            "wearability": wearability,
            "freshness": 7,
        },
    }]
    assert filter_deliverable_outfits(rows) == []


def test_soft_quality_compromise_can_still_be_delivered_as_explicit_degraded():
    rows = [{
        "outfit_id": "look-soft",
        "review_status": "rejected",
        "dimension_scores": {
            "request_relevance": 8,
            "request_specificity": 7,
            "outfit_coordination": 6,
            "wearability": 8,
            "freshness": 6,
        },
        "review_feedback": "配色仍可改善",
        "review_assessment": {"protocol_status": "valid", "constraint_status": "satisfied"},
    }]
    kept = filter_deliverable_outfits(rows)
    assert [row["outfit_id"] for row in kept] == ["look-soft"]
    assert kept[0]["delivery_tier"] == "degraded_usable"
    assert kept[0]["degraded_reason"] == "配色仍可改善"


def test_approval_cannot_override_its_own_functional_or_evidence_caveat():
    rows = [{
        "outfit_id": "look-self-contradictory",
        "review_status": "approved",
        "acceptance_status": "STAGED",
        "review": {
            "approved": True,
            "issues": [],
            "feedback": "整体配色统一，但大衣为开襟针织，保暖有限。",
        },
    }]
    assert filter_deliverable_outfits(rows) == []
    assert review_text_has_functional_caveat(["大衣为开襟针织，保暖有限。"])
    # A disclosed style compromise is useful feedback, not a safety claim.
    assert not review_text_has_functional_caveat(["上台正式感略弱，整体仍完整。"])


def test_candidate_specific_feedback_is_never_attached_to_another_outfit():
    rows = [
        {"item_ids": ["top-1", "bottom-1", "shoe-1"],
         "slot_items": {"footwear": "shoe-1"},
         "reasons": ["方案 2 的靴子更正式。浅色上衣适合通勤。"]},
        {"item_ids": ["top-2", "bottom-2", "shoe-1"],
         "slot_items": {"footwear": "shoe-1"},
         "reasons": ["这套配色更轻松。"]},
    ]
    finalize_batch_reasons(rows)
    assert rows[0]["reasons"] == [
        "浅色上衣适合通勤",
        "与方案 2 实际复用：鞋履。",
    ]
    assert all("方案 2 的靴子" not in reason for row in rows for reason in row["reasons"])


def test_item_advice_boundary_filters_and_reassigns_ids():
    result = {
        "status": "completed",
        "summary": "三套示例。",
        "sample_outfits": [
            {"outfit_id": "model-1", "item_ids": ["anchor", "shoe"], "reasoning": "可试穿。",
             "review_status": "approved"},
            {"outfit_id": "model-2", "item_ids": ["anchor", "shoe2"], "reasoning": "未审核。",
             "review_status": "unreviewed"},
            {"outfit_id": "model-3", "item_ids": ["anchor", "shoe3"], "reasoning": "违规。",
             "review_status": "rejected",
             "review_assessment": {"protocol_status": "valid", "constraint_status": "violated"}},
        ],
    }
    finalized = finalize_task_result("item_advice", result)
    assert len(finalized["sample_outfits"]) == 1
    kept = finalized["sample_outfits"][0]
    assert kept["outfit_id"] != "model-1" and kept["outfit_id"].startswith("look-")
    assert kept["delivery_tier"] == "strict_pass"


def test_color_conflict_removes_disputed_color_claims_and_marks_item():
    coat = {"item_id": "coat", "name": "Black coat", "item_type": "outerwear",
            "color": "black", "color_conflict": True}
    outfit = {
        "item_ids": ["coat", "white-shirt"],
        "reasoning": "黑色外套配白色衬衫很协调。轮廓利落。",
        "reasons": ["黑色外套和白色衬衫呼应，整体利落。"],
    }
    annotate_outfit_color_conflicts(outfit, [coat])
    assert coat["item_id"] != ""
    assert "黑色" not in outfit["reasoning"]
    assert "轮廓利落" in outfit["reasoning"]
    assert outfit["color_conflict_item_ids"] == ["coat"]
    assert outfit["item_usage"]["coat"] == COLOR_CONFLICT_USAGE
    result = {"summary": "黑色外套配白色裤子。版型简洁。", "wardrobe_matches": [coat],
              "sample_outfits": [outfit]}
    annotate_result_color_conflicts(result)
    assert "黑色" not in result["summary"]
    assert coat["usage"] == COLOR_CONFLICT_USAGE


def test_response_presence_is_independent_of_business_success():
    failed = SimpleNamespace(
        final_payload={"status": "failed"},
        result={"message": "工具服务暂时超时，请稍后重试。", "error_code": "TOOL_TIMEOUT"},
        outfits=(),
    )
    empty = SimpleNamespace(
        final_payload={"status": "completed"}, result={}, outfits=(),
    )
    assert _response_presence_grade(failed)["status"] == "pass"
    assert _response_presence_grade(failed)["mode"] == "explained_error"
    assert _response_presence_grade(empty)["status"] == "fail"


def test_permission_gate_is_evaluation_only():
    assert issubclass(EvalMultiTaskWorkflow, MultiTaskWorkflow)
    assert "allow_wardrobe_read" not in TaskExecutionInput.model_fields
    assert should_deny_wardrobe_read("别读取衣柜，直接说", "")
    assert should_deny_wardrobe_read("继续", "wardrobe_read_permission")
    assert not should_deny_wardrobe_read("允许读取衣柜", "wardrobe_read_permission")
