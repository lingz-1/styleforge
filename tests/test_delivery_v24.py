"""Regression tests for durable delivery and isolated preference extraction."""

import importlib
import sys
from threading import BoundedSemaphore, Lock
from time import perf_counter

from fastapi import HTTPException
import psycopg
import pytest

from styleforge.llm.client import _REQUEST_DEADLINE, llm_request_deadline
from styleforge.llm.turn_budget import TurnBudget, budget
from styleforge.models.task import TaskExecutionInput
from styleforge.repositories import task_recovery as recovery
from styleforge.repositories.database import database_session, initialize_database
from styleforge.workflow import task_workflow as tasks


def test_public_replay_omits_legacy_private_profiles():
    from styleforge.agentic.context.prompt_security import redact_response

    private = {"user_context": {"preferences": {
        "evaluation_profile": {"weights": {}}, "memory_profile": [{"value": "private"}],
    }}, "raw_preferences": ["private"]}
    assert redact_response(private) == {
        "user_context": {"preferences": {"evaluation_profile": {"weights": {}}}}
    }


@pytest.fixture
def turn(db_dsn, monkeypatch):
    monkeypatch.setenv("STYLEFORGE_DATABASE_DSN", db_dsn)
    sys.modules.pop("styleforge.api", None)
    api = importlib.import_module("styleforge.api")
    initialize_database(db_dsn)
    with database_session(db_dsn) as c:
        sid = api.create_chat_session(c, user_id="u")["session_id"]
    return api, TaskExecutionInput(
        user_id="u", request="这次不穿红色", session_id=sid, idempotency_key="turn-1"
    )


def test_delivery_rollback_does_not_publish_cache_or_partial_state(turn, db_dsn, monkeypatch):
    api, request = turn
    writes = []
    monkeypatch.setattr(api, "cache_session_outfit", lambda *args: writes.append(args))
    before = api._resolve_session_turn(request)
    payload = {
        "task_type": "style_advice", "run_id": "deliver", "status": "needs_clarification",
        "result": {}, "agentic_outcome": {
            "status": "needs_clarification",
            "thread_context": {"thread_grounding": {"pending_field": "date"}},
        },
    }
    with monkeypatch.context() as scoped:
        def break_response(c, **kwargs):
            c.execute("SELECT 1/0")
        scoped.setattr(api, "save_task_response", break_response)
        with pytest.raises(psycopg.errors.DivisionByZero):
            api._commit_delivery(request, payload)
    assert not writes
    with database_session(db_dsn) as c:
        assert c.execute("SELECT count(*) FROM interaction_events").fetchone()[0] == 0
        assert len(api.list_messages(c, request.session_id)) == 1
        assert api.get_chat_session_context(c, "u", request.session_id) == before
    assert api._commit_delivery(request, payload)["message_id"]
    assert len(writes) == 1
    with database_session(db_dsn) as c:
        assert c.execute("SELECT count(*) FROM interaction_events").fetchone()[0] == 1
        assert len(api.list_messages(c, request.session_id)) == 2
        state = api.get_chat_session_context(c, "u", request.session_id)
        assert state["thread_grounding"]["pending_field"] == "date"
        assert "_context_revision" not in state


def test_old_cache_cannot_replace_later_checkpoint(turn, db_dsn, monkeypatch):
    api, request = turn
    stale = {"_context_revision": 1, "current_item_ids": ["wrong"], "thread_grounding": {}}
    monkeypatch.setattr(api, "get_session_outfit_cache", lambda *args: stale)
    with database_session(db_dsn) as c:
        for key in ("first", "latest"):
            api.set_chat_session_context(c, "u", request.session_id, {
                "current_item_ids": [key], "master_pending": {"recovery_id": key},
            })
    context = api._resolve_session_turn(request)
    assert context["current_item_ids"] == ["latest"]
    assert context["master_pending"]["recovery_id"] == "latest"
    assert "_context_revision" not in context


def test_concurrent_admission_is_session_local(turn, db_dsn):
    api, request = turn
    with database_session(db_dsn) as c:
        other_sid = api.create_chat_session(c, user_id="u")["session_id"]
    second = request.model_copy(update={"idempotency_key": "turn-2"})
    with database_session(db_dsn) as c:
        first = recovery.begin(c, request)
        with database_session(db_dsn) as competitor:
            with pytest.raises(HTTPException) as exc:
                recovery.begin(competitor, second)
            assert exc.value.status_code == 409
            parallel = recovery.begin(competitor, second.model_copy(update={
                "session_id": other_sid, "idempotency_key": "parallel",
            }))
            recovery.settle(competitor, parallel)
    with database_session(db_dsn) as c:
        with pytest.raises(HTTPException):
            recovery.begin(c, second)
        recovery.settle(c, first)
        assert recovery.begin(c, second)


def test_manual_correction_survives_rebuild_and_deleted_id_cannot_be_patched(turn, db_dsn):
    from styleforge.services.memory_aggregator import recompute_preference

    api, _ = turn
    pref = api.create_user_memory("u", api.MemoryCreate(
        dimension="style", attribute="style", value="复古"
    ))["preference"]
    key = pref["preference_id"]
    api.update_user_memory("u", key, api.MemoryUpdate(polarity="negative", lifecycle="short_term"))
    with database_session(db_dsn) as c:
        rebuilt = recompute_preference(c, "u", "style", "style", "复古")
        assert rebuilt["polarity"] == "negative"
        assert rebuilt["lifecycle"] == "short_term"
        assert rebuilt["decay_policy"] == "normal" and rebuilt["expires_at"]
    api.forget_user_memory("u", key)
    with pytest.raises(HTTPException) as exc:
        api.update_user_memory("u", key, api.MemoryUpdate(polarity="positive"))
    assert exc.value.status_code == 404


def test_memory_pool_is_bounded_and_does_not_inherit_the_request(monkeypatch):
    workflow = tasks.MultiTaskWorkflow.__new__(tasks.MultiTaskWorkflow)
    workflow.llm_client = object()
    workflow.defer_memory_extraction = True
    workflow._memory_futures = set()
    workflow._memory_futures_lock = Lock()
    slots = BoundedSemaphore(1)
    monkeypatch.setattr(tasks, "_MEMORY_SLOTS", slots)
    observed = []

    def extract(task, **kwargs):
        observed.append((budget.get(), recovery.current_ticket.get(), _REQUEST_DEADLINE.get(), kwargs))

    monkeypatch.setattr(workflow, "_extract_memories", extract)
    request = TaskExecutionInput(user_id="u", request="我平时喜欢宽松的上衣")
    worker = tasks.turn_context.set({"worker": True})
    try:
        assert not workflow._process_memories(request)
    finally:
        tasks.turn_context.reset(worker)
    foreground = TurnBudget(calls=0)
    token = budget.set(foreground)
    job = recovery.current_ticket.set(recovery.Ticket("test-origin", 1))
    try:
        with llm_request_deadline(0.1):
            with slots:
                assert not workflow._process_memories(request)
            assert workflow._process_memories(request)
            assert workflow.wait_for_background_tasks()
            assert len(observed) == 1
            pool, ticket, deadline, kwargs = observed[0]
            assert pool is not foreground and pool.max_calls == 2 and ticket is None
            assert deadline > perf_counter() + 1
            assert kwargs["observed_at"] and kwargs["origin_id"].startswith("language:test-origin:")
            assert budget.get() is foreground and foreground.calls == 0
    finally:
        recovery.current_ticket.reset(job)
        budget.reset(token)


def test_manual_preference_rejects_private_fields_and_untrusted_scopes(turn, db_dsn):
    api, _ = turn
    for payload in (
        {"dimension": "style", "attribute": "employer", "value": "上班族"},
        {"dimension": "garment", "attribute": "brand", "value": "我的手机13800001111"},
    ):
        with pytest.raises(HTTPException) as exc:
            api.create_user_memory("u", api.MemoryCreate(**payload))
        assert exc.value.status_code == 422
    with pytest.raises(HTTPException) as exc:
        api.record_user_event("u", api.BehaviorEventCreate(
            event_type="explicit_preference", features={
                "dimension": "style", "attribute": "style", "value": "复古",
                "scope": {"occasions": ["1月在北京"]},
            }
        ))
    assert exc.value.status_code == 422
    with database_session(db_dsn) as c:
        assert c.execute("SELECT count(*) FROM interaction_events").fetchone()[0] == 0
        assert not api.list_preferences(c, "u")
