from types import SimpleNamespace

import pytest

from styleforge.models.task import TaskExecutionInput
from styleforge.orchestration.semantic_router import LlmTaskRouter
from styleforge.orchestration.supervisor import turn_context, validate_plan
from styleforge.workflow.master_turn import execute_plan
from styleforge.workflow.task_workflow import _merge_llm_usage, _semantic_route_usage
from tests.llm.fake_llm import FakeLlm


REQUEST = "推荐通勤穿搭，再分析衣橱缺口"


def plan():
    return {
        "task_type": "multi_task",
        "steps": [
            {"task_type": "outfit_recommend", "request": "推荐通勤穿搭"},
            {"task_type": "wardrobe_gap", "request": "分析衣橱缺口"},
        ],
    }


@pytest.mark.parametrize("intent", ["unknown", "out_of_scope", "general_chat"])
def test_conversation_skips_workers(intent):
    route = LlmTaskRouter(FakeLlm([{"task_type": intent, "reply": "你好"}])).route("你好").route
    output = execute_plan(None, None, route, None, None, None)
    assert output["result"]["summary"] == "你好"
    assert (output["status"] == "needs_clarification") == (intent == "unknown")


@pytest.mark.parametrize(
    "change",
    [
        {"depends_on": [1]},
        {"depends_on": [-1]},
        {"request": "虚构的采购要求"},
        {"task_type": "multi_task"},
        {"request": REQUEST},
        {"depends_on": [False]},
    ],
)
def test_reject_unsafe_steps(change):
    data = plan()
    data["steps"][1].update(change)
    with pytest.raises(ValueError):
        validate_plan(data, REQUEST)


def test_workers_are_scoped_and_cannot_use_parent_key():
    seen = []

    def worker(task, session_context):
        seen.append((task.request, task.idempotency_key, turn_context.get()["original_request"]))
        return {
            "task_type": task.requested_task_type.value,
            "status": "completed",
            "request": task.request,
            "result": {"summary": "已完成"},
            "llm_call_count": 2,
        }

    task = TaskExecutionInput(user_id="u", request=REQUEST, idempotency_key="parent")
    token = turn_context.set({"recent": [{"role": "user", "content": "只穿黑色"}]})
    try:
        output = execute_plan(
            SimpleNamespace(_execute_scoped=worker),
            task,
            validate_plan(plan(), REQUEST),
            None,
            _semantic_route_usage,
            _merge_llm_usage,
        )
        assert seen == [("推荐通勤穿搭", "", REQUEST), ("分析衣橱缺口", "", REQUEST)]
        assert output["llm_call_count"] == 4
        assert "worker" not in turn_context.get()
    finally:
        turn_context.reset(token)


def test_failed_dependency_blocks_child():
    data = plan()
    data["steps"][1]["depends_on"] = [0]
    task = TaskExecutionInput(user_id="u", request=REQUEST)
    worker = SimpleNamespace(
        _execute_scoped=lambda *a, **k: {
            "status": "infeasible",
            "result": {"summary": "衣橱为空"},
        }
    )
    output = execute_plan(
        worker, task, validate_plan(data, REQUEST), None, _semantic_route_usage, _merge_llm_usage
    )
    assert output["status"] == "infeasible"
    assert output["result"]["pending"] == ["分析衣橱缺口"]


def test_history_lookup_only_once_and_with_a_grounded_term():
    from styleforge.orchestration.supervisor import history_lookup

    seen = []

    def lookup(term):
        seen.append(term)
        return [{"role": "user", "content": "黑外套是羊毛的"}]

    token = history_lookup.set(lookup)
    context = turn_context.set({"recent": []})
    try:
        llm = FakeLlm(
            [{"task_type": "history_lookup", "query": "黑外套"}, {"task_type": "item_advice"}]
        )
        result = LlmTaskRouter(llm).route("之前那件黑外套怎么搭配")
        assert result.llm_usage["logical_calls"] == 2
        assert seen == ["黑外套"]
        assert "羊毛" in llm.calls[-1]["user"]
    finally:
        history_lookup.reset(token)
        turn_context.reset(context)


def test_master_cannot_dispatch_a_blocked_step():
    from styleforge.orchestration.supervisor import Plan
    from styleforge.workflow.master_turn import choose_next

    workflow = SimpleNamespace(
        agent_model_call_timeout_seconds=10, llm_client=FakeLlm([{"next_step": 0}])
    )
    with pytest.raises(ValueError, match="blocked"):
        choose_next(workflow, REQUEST, Plan.model_validate(plan()).steps, [1], {})


def test_response_format_echo_does_not_override_intent():
    llm = FakeLlm([{**plan(), "type": "json_object"}])
    assert LlmTaskRouter(llm).route(REQUEST).route.task_type.value == "multi_task"


def test_migrate_existing_runs_and_accept_new_intents(db_dsn):
    from styleforge.repositories.database import database_session, initialize_database
    from styleforge.repositories.task_run_repository import start_task_run
    from styleforge.orchestration.task_router import TaskType
    from styleforge.orchestration.supervisor import MasterIntent

    initialize_database(db_dsn)
    with database_session(db_dsn) as conn:
        conn.execute("UPDATE schema_meta SET value='19' WHERE key='schema_version'")
        conn.execute("ALTER TABLE task_runs DROP CONSTRAINT task_runs_task_type_check")
        conn.execute(
            "ALTER TABLE task_runs ADD CONSTRAINT task_runs_task_type_check "
            "CHECK (task_type IN ('style_advice','outfit_recommend','outfit_modify',"
            "'wardrobe_compatibility','wardrobe_gap','item_advice'))"
        )
        old = start_task_run(conn, user_id="u", task_type=TaskType.STYLE_ADVICE, request="原有任务")
    initialize_database(db_dsn)
    initialize_database(db_dsn)
    with database_session(db_dsn) as conn:
        for intent in MasterIntent:
            start_task_run(conn, user_id="u", task_type=intent, request="新任务")
        assert (
            conn.execute("SELECT request FROM task_runs WHERE run_id=%s", (old,)).fetchone()[0]
            == "原有任务"
        )
        assert conn.execute("SELECT count(*) FROM task_runs").fetchone()[0] == 1 + len(MasterIntent)


def test_parallel_resume_preserves_completed_step(db_dsn):
    from threading import Barrier
    from styleforge.orchestration.supervisor import resume_state, worker_route
    from styleforge.repositories.database import initialize_database, database_session
    from styleforge.repositories.chat_repository import (
        create_chat_session,
        get_chat_session_context,
    )

    initialize_database(db_dsn)
    with database_session(db_dsn) as conn:
        sid = create_chat_session(conn, user_id="u")["session_id"]
    task = TaskExecutionInput(user_id="u", request=REQUEST, session_id=sid)
    route = validate_plan(plan(), REQUEST)
    barrier = Barrier(2, timeout=3)
    calls = []

    def work(child, session_context):
        assert worker_route.get().task_type == child.requested_task_type
        calls.append(child.request)
        if not resume_state.get():
            barrier.wait()
            if child.request.startswith("分析"):
                raise RuntimeError("temporary")
        return {"request": child.request, "status": "completed", "result": {"summary": "ok"}}

    worker = SimpleNamespace(_execute_scoped=work, database_path=db_dsn)
    first = execute_plan(worker, task, route, None, _semantic_route_usage, _merge_llm_usage)
    assert first["result"]["retryable"] == ["分析衣橱缺口"]
    with database_session(db_dsn) as conn:
        saved = get_chat_session_context(conn, "u", sid)["master_pending"]
    token = resume_state.set(saved)
    try:
        second = execute_plan(worker, task, route, None, _semantic_route_usage, _merge_llm_usage)
    finally:
        resume_state.reset(token)
    assert second["status"] == "completed" and len(second["result"]["tasks"]) == 2
    assert calls.count("推荐通勤穿搭") == 1
    with database_session(db_dsn) as conn:
        assert "master_pending" not in get_chat_session_context(conn, "u", sid)


def test_shared_limits():
    from styleforge.llm.turn_budget import TurnBudget

    def generate(**kwargs):
        assert 0 < kwargs["max_tokens"] < 1000
        return SimpleNamespace(usage=SimpleNamespace(total_tokens=75))

    pool = TurnBudget(calls=1, tokens=1000)
    pool.invoke(generate, messages=[], timeout=30)
    assert pool.snapshot()["tokens"] == 75
    for limited in (pool, TurnBudget(seconds=0), TurnBudget(tokens=100)):
        with pytest.raises(TimeoutError):
            limited.invoke(generate, messages=[], timeout=30)


def test_ambiguous_low_confidence_requests_clarification():
    route = LlmTaskRouter(FakeLlm([{"task_type": "outfit_recommend", "confidence": 0.2}])).route(
        "弄一下"
    )
    assert route.route.extracted.get("needs_clarification")


def test_coat_aliases_preserve_ambiguity():
    from tests.helpers import make_item
    from styleforge.tools.extension_items import resolve_anchor_items

    coats = [make_item(k, k, "black coat", "black") for k in ("outerwear", "outwear")]
    assert len(resolve_anchor_items(coats, "那件黑色外套怎么搭配")) == 2
    assert resolve_anchor_items(coats, "那件黑色外套怎么搭配", item_id="outwear") == coats[1:]


def test_dynamic_parallel_plan_only_uses_ready_tasks():
    from styleforge.orchestration.supervisor import Plan
    from styleforge.workflow.master_turn import choose_next

    workflow = SimpleNamespace(
        agent_model_call_timeout_seconds=10, llm_client=FakeLlm([{"next_step": 1, "parallel": [0]}])
    )
    with pytest.raises(ValueError, match="parallel"):
        choose_next(workflow, REQUEST, Plan.model_validate(plan()).steps, [1], {})
