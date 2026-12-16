from __future__ import annotations

from styleforge.models.task_session import (
    TaskSessionState,
    TaskPhase,
    bind_task_session,
    reduce_task_session,
    task_session_from_context,
)
from styleforge.models.task import TaskExecutionInput
from styleforge.orchestration.task_router import TaskType
from styleforge.repositories.database import database_session, initialize_database
from styleforge.repositories.task_run_repository import (
    finish_task_run,
    get_task_run,
    start_task_run,
)
from styleforge.workflow.task_workflow import (
    MultiTaskWorkflow, _wardrobe_blocked, _restore_task_input_from_state,
    _explicit_revert_request,
)


def test_unsuccessful_turn_keeps_explicit_anchor_for_resume():
    state = reduce_task_session(
        {}, {"task_type": "item_advice", "status": "infeasible"},
        request="这件怎么配", fallback_max_results=1, selected_item_id="known",
    )
    task = TaskExecutionInput(user_id="user", request="继续")
    assert _restore_task_input_from_state(task, state).item_id == "known"
    changed = task.model_copy(update={"item_id": "new"})
    assert _restore_task_input_from_state(changed, state).item_id == "new"


def test_wardrobe_permission_needs_explicit_consent():
    payload = _clarification_payload()
    payload["route"]["extracted"]["pending_field"] = "wardrobe_read_permission"
    state = reduce_task_session({}, payload, request="别看我衣柜", fallback_max_results=1)
    task = TaskExecutionInput(user_id="user", request="继续")
    assert _wardrobe_blocked(task, state)
    allowed = task.model_copy(update={"request": "允许读取衣橱"})
    assert not _wardrobe_blocked(allowed, state)
    assert _wardrobe_blocked(allowed.model_copy(update={"allow_wardrobe_read": False}), state)
    assert not _explicit_revert_request("别换回原来的那件")
    assert not _explicit_revert_request("还是穿黑色吧")
    assert _explicit_revert_request("换回之前那件")


def _clarification_payload() -> dict:
    return {
        "run_id": "run-1",
        "task_type": "style_advice",
        "status": "needs_clarification",
        "route": {
            "reason": "llm_semantic_route:provider_classification",
            "extracted": {
                "task_spec": {
                    "request": "结合衣橱搭一套港风复古。",
                    "task_type": "style_advice",
                    "goal": "完成港风复古搭配",
                },
            },
        },
        "result": {
            "status": "needs_clarification",
            "clarification_question": "用于什么场合，是否需要久走？",
        },
    }


def test_task_session_reducer_owns_the_next_turn_after_clarification() -> None:
    state = reduce_task_session(
        {}, _clarification_payload(),
        request="结合衣橱搭一套港风复古。", fallback_max_results=3,
    )
    context = bind_task_session({}, state)

    assert state.phase is TaskPhase.NEED_USER
    assert state.owns_next_turn is True
    assert state.original_request == "结合衣橱搭一套港风复古。"
    assert context["active_task_state"]["phase"] == "need_user"
    assert "active_task_pending_clarification" not in context
    assert task_session_from_context(context) == state


def test_task_session_reducer_versions_and_merges_disclosure() -> None:
    first = reduce_task_session(
        {}, _clarification_payload(),
        request="结合衣橱搭一套港风复古。", fallback_max_results=3,
    )
    context = bind_task_session({}, first)
    second_payload = {
        "run_id": "run-2",
        "task_type": "style_advice",
        "status": "completed",
        "route": {
            "reason": "hybrid_route:session_task_resume",
            "extracted": {
                "task_spec": {
                    "request": "结合衣橱搭一套港风复古。\n本轮补充：周末约会，需要久走，不穿高跟鞋。",
                    "task_type": "style_advice",
                    "goal": "完成港风复古搭配",
                },
                "item_constraints": [{
                    "slot": "footwear", "source_text": "不穿高跟鞋",
                    "include_any": [], "exclude_any": ["high heel", "stiletto"],
                }],
            },
        },
        "result": {"status": "completed"},
    }
    second = reduce_task_session(
        context, second_payload,
        request="周末约会，需要久走，不穿高跟鞋。", fallback_max_results=3,
    )

    assert second.task_id == "run-1"
    assert second.last_completed_run_id == "run-2"
    assert second.version == 2
    assert second.phase is TaskPhase.COMPLETED
    assert second.disclosed_facts == ["周末约会，需要久走，不穿高跟鞋。"]
    assert second.constraints[0]["exclude_any"] == ["high heel", "stiletto"]


def test_compatibility_candidate_is_persisted_from_completed_result() -> None:
    candidate = {
        "item_id": "candidate-1",
        "name": "奶油色薄开衫",
        "item_type": "outerwear",
        "color": "cream",
    }
    payload = {
        "run_id": "run-candidate",
        "task_type": "wardrobe_compatibility",
        "status": "completed",
        "route": {"extracted": {"task_spec": {
            "request": "这件值不值得买？",
            "task_type": "wardrobe_compatibility",
        }}},
        "result": {"status": "completed", "candidate_item": candidate},
    }

    state = reduce_task_session(
        {}, payload, request="这件值不值得买？", fallback_max_results=1,
    )

    assert state.candidate_item == candidate


def test_v1_task_object_migrates_once_without_flat_mirrors() -> None:
    state = task_session_from_context({
        "current_item_ids": ["item-1"],
        "active_task_state": {
            "schema_version": "styleforge.task-session.v1",
            "version": 1,
            "task_type": "wardrobe_gap",
            "phase": "need_user",
            "task_spec": {"task_type": "wardrobe_gap", "request": "继续分析"},
            "extracted": {"scenarios": ["商务差旅"]},
            "max_results": 1,
        },
    })

    assert state is not None
    assert state.schema_version == "styleforge.task-session.v2"
    assert state.task_type == "wardrobe_gap"
    assert state.phase is TaskPhase.NEED_USER
    assert state.max_results == 1
    assert state.current_item_ids == ["item-1"]


def test_early_v2_fixture_migrates_phase_and_string_constraints() -> None:
    state = task_session_from_context({
        "active_task_state": {
            "schema_version": "styleforge.task-session.v2",
            "version": 1,
            "task_type": "style_advice",
            "phase": "awaiting_user",
            "original_request": "帮我搭一套法式简约。",
            "task_spec": {
                "task_type": "style_advice",
            },
            "constraints": ["目标风格是法式简约", "只使用可验证衣橱事实"],
            "max_results": 3,
        },
    })

    assert state is not None
    assert state.phase is TaskPhase.NEED_USER
    assert state.owns_next_turn is True
    assert state.task_spec["request"] == "帮我搭一套法式简约。"
    assert state.constraints == [
        {"source_text": "目标风格是法式简约", "source": "legacy_session"},
        {"source_text": "只使用可验证衣橱事实", "source": "legacy_session"},
    ]


def test_modify_session_keeps_latest_outfit_and_appends_adjustment_ledger() -> None:
    first_payload = {
        "run_id": "run-mod-1",
        "task_type": "outfit_modify",
        "status": "completed",
        "route": {"extracted": {"task_spec": {
            "request": "把鞋换成乐福鞋", "task_type": "outfit_modify",
        }}},
        "result": {
            "status": "completed",
            "current_outfit_id": "outfit-v2",
            "target_slot": "footwear",
            "replaced_item_ids": ["shoe-old"],
            "added_item_ids": ["shoe-new"],
            "alternatives": [{"outfit_id": "outfit-v2", "item_ids": ["top", "shoe-new"]}],
        },
    }
    first = reduce_task_session(
        {"current_outfit_id": "outfit-v2", "current_item_ids": ["top", "shoe-new"]},
        first_payload,
        request="把鞋换成乐福鞋",
        fallback_max_results=1,
    )
    context = bind_task_session({}, first)
    second_payload = {
        **first_payload,
        "run_id": "run-mod-2",
        "result": {
            **first_payload["result"],
            "current_outfit_id": "outfit-v3",
            "target_slot": "top",
            "replaced_item_ids": ["top"],
            "added_item_ids": ["shirt"],
            "alternatives": [{"outfit_id": "outfit-v3", "item_ids": ["shirt", "shoe-new"]}],
        },
    }
    second = reduce_task_session(
        {**context, "current_outfit_id": "outfit-v3", "current_item_ids": ["shirt", "shoe-new"]},
        second_payload,
        request="上衣再换成衬衫",
        fallback_max_results=1,
    )

    assert second.current_outfit_id == "outfit-v3"
    assert second.current_item_ids == ["shirt", "shoe-new"]
    assert [row["target_slot"] for row in second.adjustment_ledger] == ["footwear", "top"]


def test_modify_session_does_not_replace_active_ledger_with_stale_flat_mirror() -> None:
    previous_payload = {
        "run_id": "run-mod-1",
        "task_type": "outfit_modify",
        "status": "completed",
        "route": {"reason": "hybrid_route:session_task_resume", "extracted": {
            "task_spec": {"request": "把硬外套换成柔软开衫", "task_type": "outfit_modify"},
        }},
        "result": {
            "status": "completed",
            "current_outfit_id": "outfit-v2",
            "target_slot": "outerwear",
            "replaced_item_ids": ["coat-hard"],
            "added_item_ids": ["coat-soft"],
            "alternatives": [{
                "outfit_id": "outfit-v2",
                "item_ids": ["dress", "coat-soft", "shoes"],
            }],
        },
    }
    first = reduce_task_session(
        {
            "current_outfit_id": "outfit-v2",
            "current_item_ids": ["dress", "coat-soft", "shoes"],
            "adjustment_ledger": [{"source": "seed", "item_ids": ["dress", "coat-hard", "shoes"]}],
        },
        previous_payload,
        request="把硬外套换成柔软开衫",
        fallback_max_results=1,
    )
    context = bind_task_session(
        {
            "current_outfit_id": "outfit-v2",
            "current_item_ids": ["dress", "coat-soft", "shoes"],
            "adjustment_ledger": [{"source": "seed", "item_ids": ["dress", "coat-hard", "shoes"]}],
        },
        first,
    )
    clarification_payload = {
        "run_id": "run-mod-2",
        "task_type": "outfit_modify",
        "status": "needs_clarification",
        "route": {"reason": "hybrid_route:session_task_resume", "extracted": {
            "task_spec": {"request": "再暖一点", "task_type": "outfit_modify"},
        }},
        "result": {
            "status": "needs_clarification",
            "message": "是否保持当前开衫？",
            "clarification_question": "是否保持当前开衫？",
            "alternatives": [],
        },
    }

    second = reduce_task_session(
        context,
        clarification_payload,
        request="再暖一点",
        fallback_max_results=1,
    )

    assert second.phase is TaskPhase.NEED_USER
    assert [row.get("source") for row in second.adjustment_ledger] == ["seed", None]
    assert second.adjustment_ledger[-1]["replaced_item_ids"] == ["coat-hard"]


def test_completed_task_resume_replays_durable_result_without_router(db_dsn: str) -> None:
    initialize_database(db_dsn)
    result = {
        "status": "completed",
        "current_outfit_id": "outfit-v2",
        "target_slot": "footwear",
        "replaced_item_ids": ["shoe-old"],
        "added_item_ids": ["shoe-new"],
        "locked_item_ids": ["top"],
        "alternatives": [{
            "outfit_id": "outfit-v2",
            "item_ids": ["top", "shoe-new"],
            "reasoning": "只替换鞋履。",
            "replaced_item_ids": ["shoe-old"],
            "added_item_ids": ["shoe-new"],
            "locked_item_ids": ["top"],
            "hard_valid": True,
        }],
        "message": "已完成修改。",
    }
    with database_session(db_dsn) as connection:
        source_run_id = start_task_run(
            connection,
            user_id="u",
            task_type=TaskType.OUTFIT_MODIFY,
            request="把鞋换成乐福鞋",
        )
        finish_task_run(
            connection,
            run_id=source_run_id,
            status="completed",
            context_pack={"request_context": {"task_type": "outfit_modify"}},
            result=result,
            diagnostics={"llm": {"logical_calls": 3}},
        )

    state = TaskSessionState(
        task_type="outfit_modify",
        phase=TaskPhase.COMPLETED,
        last_completed_run_id=source_run_id,
        task_spec={"request": "把鞋换成乐福鞋", "task_type": "outfit_modify"},
        extracted={"target_slot": "footwear"},
        current_outfit_id="outfit-v2",
        current_item_ids=["top", "shoe-new"],
        max_results=1,
    )
    workflow = object.__new__(MultiTaskWorkflow)
    workflow.database_path = db_dsn
    workflow.llm_client = object()

    payload = workflow.execute(
        TaskExecutionInput(
            user_id="u",
            request="接着来，还是刚才那身。",
            session_id="s",
        ),
        session_context=bind_task_session({}, state),
    )

    assert payload["status"] == "completed"
    assert payload["result"] == result
    assert payload["recovered_from_completed_task"] is True
    assert payload["llm_call_count"] == 0
    assert payload["run_id"] != source_run_id
    with database_session(db_dsn) as connection:
        replay = get_task_run(
            connection, user_id="u", run_id=payload["run_id"]
        )
    assert replay is not None
    assert replay["status"] == "completed"
    assert replay["diagnostics"]["source_run_id"] == source_run_id
