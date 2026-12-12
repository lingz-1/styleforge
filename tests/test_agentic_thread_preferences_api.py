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
