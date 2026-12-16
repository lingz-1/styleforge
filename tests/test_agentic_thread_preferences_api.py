# -*- coding: utf-8 -*-
"""H3a-2 api.py write point (缺口 5): thread views update the moment the user
message is accepted — before execution — and the outfit-cache warm never drops
them for the next turn.

The two frozen behaviours under test:
  1. ``execute_task`` passes a ``session_context`` carrying the updated
     ``thread_preferences`` / ``thread_grounding`` into the workflow.
  2. ``_append_chat_success`` merges the pre-run thread views back into the
     outfit cache instead of overwriting them.
"""

from __future__ import annotations

import importlib
import sys

from fastapi.testclient import TestClient

from styleforge.models.task import TaskExecutionInput
from styleforge.repositories.database import database_session, initialize_database
from styleforge.services.chat_service import outfit_context_from_payload


def _import_api(db_dsn: str, monkeypatch) -> dict:
    monkeypatch.setenv("STYLEFORGE_DATABASE_DSN", db_dsn)
    sys.modules.pop("styleforge.api", None)
    api = importlib.import_module("styleforge.api")
    initialize_database(db_dsn)
    return {"api": api, "database_path": db_dsn}


def test_execute_task_updates_thread_views_before_run(db_dsn, monkeypatch) -> None:
    context = _import_api(db_dsn, monkeypatch)
    api = context["api"]
    captured: dict = {}

    class StubWorkflow:
        def execute(self, request, *, session_context=None):
            captured["session_context"] = session_context
            return {
                "run_id": "r1",
                "user_id": request.user_id,
                "request": request.request,
                "task_type": "style_advice",
                "status": "completed",
                "result": {"status": "completed", "summary": "ok"},
            }

    monkeypatch.setattr(api, "get_multi_task_workflow", lambda: StubWorkflow())

    with TestClient(api.app) as client:
        session = client.post("/users/u/chat-sessions", json={"title": ""}).json()
        response = client.post(
            "/tasks/execute",
            json={
                "user_id": "u",
                "request": "这次想穿黑一点，帮我搭一套",
                "session_id": session["session_id"],
            },
        )
        assert response.status_code == 200

    sc = captured["session_context"]
    assert sc is not None
    prefs = sc["thread_preferences"]
    assert [item["value"] for item in prefs["preferences"]] == ["black"]
    assert prefs["preferences"][0]["polarity"] == "positive"
    assert sc["thread_grounding"]["updated_at"] is not None


def test_append_chat_success_preserves_thread_views(db_dsn, monkeypatch) -> None:
    """The outfit-cache warm must never overwrite the pre-run thread views."""
    context = _import_api(db_dsn, monkeypatch)
    api = context["api"]
    # Simulate a Redis that already holds the pre-run thread views.
    pre_run = {
        "current_outfit_id": "",
        "current_item_ids": [],
        "thread_preferences": {
            "preferences": [
                {"attribute": "color", "value": "black", "polarity": "positive", "source_turn": "想穿黑一点"}
            ],
            "constraints": [],
            "style_adjustments": [],
            "updated_at": "2026-08-19T00:00:00+00:00",
        },
        "thread_grounding": {"updated_at": "2026-08-19T00:00:00+00:00"},
    }
    monkeypatch.setattr(api, "get_session_outfit_cache", lambda client, session_id: pre_run)
    written: dict = {}
    def capture_context(client, session_id, ctx, ttl):
        written.clear()
        written.update(ctx)

    monkeypatch.setattr(
        api, "cache_session_outfit", capture_context
    )

    payload = {
        "run_id": "r2",
        "task_type": "outfit_recommend",
        "route": {
            "extracted": {
                "scenarios": ["雨天通勤"],
                "task_spec": {
                    "request": "明早下雨，给我三套通勤搭配",
                    "task_type": "outfit_recommend",
                    "goal": "雨天步行通勤",
                    "scenarios": ["雨天通勤"],
                },
            },
        },
        "result": {
            "structured_result": {
                "recommendations": [{"outfit_id": "o1", "item_ids": ["top-1", "bottom-1"]}],
                "target_outfit_count": 3,
            }
        },
    }
    from styleforge.repositories.chat_repository import create_chat_session

    # Commit the session row before _append_chat_success opens its own connection
    # (its chat_messages INSERT is FK-checked against chat_sessions).
    with database_session(context["database_path"]) as connection:
        session_id = create_chat_session(connection, user_id="u", title="")["session_id"]
    request = TaskExecutionInput(
        user_id="u", session_id=session_id, request="这次想穿黑一点，帮我搭一套"
    )
    with database_session(context["database_path"]):
        api._append_chat_success(request, payload)

    assert written["current_item_ids"] == ["top-1", "bottom-1"]
    task_state = written["active_task_state"]
    assert task_state["schema_version"] == "styleforge.task-session.v2"
    assert task_state["task_type"] == "outfit_recommend"
    assert task_state["task_spec"]["goal"] == "雨天步行通勤"
    assert task_state["extracted"]["scenarios"] == ["雨天通勤"]
    assert task_state["max_results"] == 3
    assert task_state["phase"] == "completed"
    assert written["thread_preferences"]["preferences"][0]["value"] == "black"
    assert "updated_at" in written["thread_grounding"]

    clarification_payload = {
        "run_id": "r3",
        "task_type": "style_advice",
        "status": "needs_clarification",
        "route": {
            "extracted": {
                "task_spec": {
                    "request": "结合我的衣服搭一套港风复古",
                    "task_type": "style_advice",
                    "goal": "完成日常港风复古搭配",
                },
                "needs_clarification": True,
                "clarification_question": "用于什么场合，是否需要久走？",
            },
        },
        "result": {
            "status": "needs_clarification",
            "message": "用于什么场合，是否需要久走？",
            "clarification_question": "用于什么场合，是否需要久走？",
        },
    }
    api._append_chat_success(request, clarification_payload)

    task_state = written["active_task_state"]
    assert task_state["task_type"] == "style_advice"
    assert task_state["phase"] == "need_user"
    assert task_state["pending_question"] == "用于什么场合，是否需要久走？"

    api._append_chat_success(request, payload)

    assert written["active_task_state"]["phase"] == "completed"
    assert written["active_task_state"]["pending_question"] == ""


def test_regenerate_without_delivery_never_revives_the_old_outfit(db_dsn, monkeypatch) -> None:
    context = _import_api(db_dsn, monkeypatch)
    api = context["api"]
    from styleforge.models.task_session import TaskPhase, TaskSessionState
    from styleforge.repositories.chat_repository import (
        append_message,
        create_chat_session,
        set_chat_session_context,
    )

    old_payload = {
        "run_id": "old-run",
        "task_type": "outfit_recommend",
        "status": "completed",
        "result": {
            "recommendations": [{"outfit_id": "look-old", "item_ids": ["top-old", "shoe-old"]}],
        },
    }
    old_state = TaskSessionState(
        task_type="outfit_recommend",
        phase=TaskPhase.COMPLETED,
        current_outfit_id="look-old",
        current_item_ids=["top-old", "shoe-old"],
        current_candidates=[{"outfit_id": "look-old", "item_ids": ["top-old", "shoe-old"]}],
    )
    old_context = {
        **outfit_context_from_payload(old_payload),
        "active_task_state": old_state.model_dump(mode="json"),
    }
    with database_session(context["database_path"]) as connection:
        session_id = create_chat_session(connection, user_id="u", title="")["session_id"]
        set_chat_session_context(connection, "u", session_id, old_context)
        append_message(
            connection,
            session_id=session_id,
            user_id="u",
            role="assistant",
            content="旧方案",
            task_type="outfit_recommend",
            run_id="old-run",
            result_json=old_payload,
        )

    request = TaskExecutionInput(user_id="u", session_id=session_id, request="继续")
    failed_payload = {
        "run_id": "new-run",
        "task_type": "outfit_recommend",
        "status": "failed",
        "result": {"status": "failed", "message": "暂时无法生成新方案", "error_code": "EMPTY"},
    }
    api._append_chat_success(request, failed_payload)

    with database_session(context["database_path"]) as connection:
        durable = api.get_chat_session_context(connection, "u", session_id)
        resume = api.get_session_outfit_context(connection, "u", session_id)
    assert durable["outfit_bindings_reset"] is True
    assert durable["current_outfit_id"] == ""
    assert durable["current_item_ids"] == []
    assert durable["active_task_state"]["current_outfit_id"] == ""
    assert durable["active_task_state"]["current_item_ids"] == []
    assert durable["active_task_state"]["current_candidates"] == []
    assert resume["current_outfit_id"] == ""
    assert resume["current_item_ids"] == []
    assert resume["current_candidates"] == []

    fresh_payload = {
        "run_id": "fresh-run",
        "task_type": "outfit_recommend",
        "status": "completed",
        "result": {
            "recommendations": [{"outfit_id": "look-new", "item_ids": ["top-new", "shoe-new"]}],
        },
    }
    api._append_chat_success(request, fresh_payload)
    with database_session(context["database_path"]) as connection:
        durable = api.get_chat_session_context(connection, "u", session_id)
        resume = api.get_session_outfit_context(connection, "u", session_id)
    assert "outfit_bindings_reset" not in durable
    assert durable["current_outfit_id"] == "look-new"
    assert durable["current_item_ids"] == ["top-new", "shoe-new"]
    assert resume["current_outfit_id"] == "look-new"


def test_regenerate_clears_bindings_when_the_turn_is_accepted(db_dsn, monkeypatch) -> None:
    context = _import_api(db_dsn, monkeypatch)
    api = context["api"]
    from styleforge.models.task_session import TaskPhase, TaskSessionState
    from styleforge.repositories.chat_repository import (
        create_chat_session,
        set_chat_session_context,
    )

    old_state = TaskSessionState(
        task_type="outfit_recommend",
        phase=TaskPhase.COMPLETED,
        current_outfit_id="look-old",
        current_item_ids=["top-old", "shoe-old"],
        current_candidates=[{"outfit_id": "look-old", "item_ids": ["top-old", "shoe-old"]}],
    )
    old_context = {
        "current_outfit_id": "look-old",
        "current_item_ids": ["top-old", "shoe-old"],
        "current_candidates": old_state.current_candidates,
        "active_task_state": old_state.model_dump(mode="json"),
    }
    written: dict = {}
    monkeypatch.setattr(api, "set_session_outfit_cache", lambda *args, **kwargs: written.update(args[2]))
    with database_session(context["database_path"]) as connection:
        session_id = create_chat_session(connection, user_id="u", title="")["session_id"]
        set_chat_session_context(connection, "u", session_id, old_context)

    request = TaskExecutionInput(user_id="u", session_id=session_id, request="再来几套")
    updated = api._update_thread_views(request, old_context)

    with database_session(context["database_path"]) as connection:
        durable = api.get_chat_session_context(connection, "u", session_id)
    for value in (updated, written, durable):
        assert value["outfit_bindings_reset"] is True
        assert not value.get("current_outfit_id")
        assert not value.get("current_item_ids")
        assert value["active_task_state"]["current_candidates"] == []


def test_clarification_state_is_available_to_the_next_api_turn(
    db_dsn, monkeypatch,
) -> None:
    context = _import_api(db_dsn, monkeypatch)
    api = context["api"]
    observed_contexts: list[dict] = []

    class StubWorkflow:
        def execute(self, request, *, session_context=None):
            observed_contexts.append(dict(session_context or {}))
            if len(observed_contexts) == 1:
                return {
                    "run_id": "clarify-1",
                    "user_id": request.user_id,
                    "request": request.request,
                    "task_type": "style_advice",
                    "status": "needs_clarification",
                    "route": {
                        "extracted": {
                            "task_spec": {
                                "request": request.request,
                                "task_type": "style_advice",
                                "goal": "完成日常港风复古搭配",
                            },
                            "needs_clarification": True,
                            "clarification_question": "用于什么场合，是否需要久走？",
                        },
                    },
                    "result": {
                        "status": "needs_clarification",
                        "message": "用于什么场合，是否需要久走？",
                        "clarification_question": "用于什么场合，是否需要久走？",
                    },
                }
            return {
                "run_id": "clarify-2",
                "user_id": request.user_id,
                "request": request.request,
                "task_type": "style_advice",
                "status": "completed",
                "result": {"status": "completed", "summary": "ok"},
            }

    monkeypatch.setattr(api, "get_multi_task_workflow", lambda: StubWorkflow())
    with TestClient(api.app) as client:
        session = client.post("/users/u/chat-sessions", json={"title": ""}).json()
        session_id = session["session_id"]
        first = client.post("/tasks/execute", json={
            "user_id": "u",
            "request": "结合我的衣服搭一套日常港风复古。",
            "session_id": session_id,
        })
        second = client.post("/tasks/execute", json={
            "user_id": "u",
            "request": "补充一下：周末约会，需要久走，不穿高跟鞋。",
            "session_id": session_id,
        })

    assert first.status_code == 200
    assert second.status_code == 200
    resumed = observed_contexts[1]
    task_state = resumed["active_task_state"]
    assert task_state["task_type"] == "style_advice"
    assert task_state["phase"] == "need_user"
    assert task_state["task_spec"]["goal"] == "完成日常港风复古搭配"
