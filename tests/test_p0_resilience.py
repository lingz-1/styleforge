import asyncio
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import httpx
import pytest
from styleforge.common.model_failover import ModelPair, provider_breaker
from styleforge.common.resilience import (
    AgentTimeout,
    Breakers,
    Circuit,
    OpenCircuit,
    TurnExhausted,
    classify,
    run_agent,
    active,
)
from styleforge.core.config import Settings
from styleforge.core import model_api
from styleforge.llm.client import LlmCallDiagnostics, LlmUnavailable, workflow_client_from_settings
from styleforge.vision.vision_client import vision_client_from_settings
from styleforge.models.task import TaskExecutionInput
from styleforge.orchestration.supervisor import validate_plan
from styleforge.workflow.master_turn import execute_plan
from styleforge.workflow.task_workflow import _merge_llm_usage, _semantic_route_usage
from tests.test_master_turn_upgrade import plan, REQUEST


@pytest.mark.parametrize(
    "error,kind,retry",
    [
        (ValueError(), "validation", False),
        (PermissionError(), "access_denied", False),
        (TurnExhausted(), "budget", False),
        (TimeoutError(), "timeout", True),
        (ConnectionError(), "network", True),
        (OpenCircuit(), "circuit_open", True),
        (RuntimeError(), "internal", False),
    ],
)
def test_fault_policy(error, kind, retry):
    fault = classify(error)
    assert fault.kind == kind and fault.retryable == retry


@pytest.mark.parametrize(
    "status,kind",
    [(400, "invalid_request"), (403, "access_denied"), (429, "rate_limit"), (503, "upstream")],
)
def test_wrapped_http(status, kind):
    error = LlmUnavailable("provider error")
    error.__cause__ = httpx.HTTPStatusError(
        "x",
        request=httpx.Request("POST", "https://example.invalid"),
        response=httpx.Response(status),
    )
    assert classify(error).kind == kind


def test_half_open():
    now = [10]
    breaker = Circuit(2, 5, lambda: now[0])
    for _ in range(2):
        with pytest.raises(TimeoutError):
            breaker.call(lambda: (_ for _ in ()).throw(TimeoutError()))
    with pytest.raises(OpenCircuit):
        breaker.enter()
    now[0] = 15
    ticket = breaker.enter()
    with pytest.raises(OpenCircuit):
        breaker.enter()
    breaker.finish(ticket, False)
    assert breaker.call(lambda: 1) == 1


def execute(worker):
    return execute_plan(
        worker,
        TaskExecutionInput(user_id="u", request=REQUEST),
        validate_plan(plan(), REQUEST),
        None,
        _semantic_route_usage,
        _merge_llm_usage,
    )["result"]


def test_independent_timeout_and_breaker():
    release = Event()
    seen = []

    def work(task, session_context):
        if task.request.startswith("分析"):
            seen.append(task.request)
            release.wait(3)
        return {"request": task.request, "status": "completed", "result": {"summary": "ok"}}

    worker = SimpleNamespace(
        _execute_scoped=work, agent_time_budget_seconds=0.12, agent_breakers=Breakers()
    )
    try:
        for _ in range(3):
            res = execute(worker)
            assert res["tasks"][0]["status"] == "completed"
            assert res["tasks"][1]["fault"] == "timeout"
            assert res["degraded"]
        assert execute(worker)["tasks"][1]["fault"] == "circuit_open"
        assert len(seen) == 3
    finally:
        release.set()


def test_recover_once_before_dispatch():
    calls = []

    def work(task, session_context):
        calls.append(task.request)
        if task.request.startswith("分析") and calls.count(task.request) == 1:
            raise ConnectionError("private")
        return {"request": task.request, "status": "completed", "result": {"summary": "ok"}}

    res = execute(SimpleNamespace(_execute_scoped=work))
    assert res["tasks"][1]["recovery"] == "retried_before_dispatch"
    assert len(calls) == 3 and not res["degraded"]


def test_no_replay_or_leak_after_dispatch():
    calls = []

    def work(task, session_context):
        calls.append(task.request)
        active.get().run_id = "id"
        raise ConnectionError("private")

    res = execute(SimpleNamespace(_execute_scoped=work))
    assert len(calls) == 2 and "private" not in str(res)
    assert all(x["recovery"] == "checkpoint" for x in res["tasks"])


def test_stale_transaction_rolls_back(db_dsn):
    from styleforge.repositories.database import database_session, initialize_database

    initialize_database(db_dsn)
    release = Event()
    started = Event()
    done = Event()

    def late():
        try:
            with database_session(db_dsn) as c:
                c.execute("INSERT INTO schema_meta(key,value) VALUES ('late','1')")
                started.set()
                release.wait(3)
        finally:
            done.set()

    try:
        with pytest.raises(AgentTimeout):
            run_agent(SimpleNamespace(agent_time_budget_seconds=0.4), "worker", late)
        assert started.is_set()
    finally:
        release.set()
    assert done.wait(3)
    with database_session(db_dsn) as c:
        assert c.execute("SELECT value FROM schema_meta WHERE key='late'").fetchone() is None


def test_vision_switch_and_provider_breaker(monkeypatch):
    provider_breaker.cache_clear()
    cfg = replace(
        Settings.from_env(),
        vision_enabled=True,
        vision_model="primary-test",
        vision_base_url="https://primary.invalid",
        vision_api_key="one",
        vision_backup=("https://secondary.invalid", "secondary-test", "two"),
    )
    calls = []

    def send(url, **kwargs):
        primary = url.startswith("https://primary.")
        calls.append(primary)
        assert kwargs["headers"]["Authorization"] == "Bearer " + ("one" if primary else "two")
        return httpx.Response(
            503 if primary else 200,
            request=httpx.Request("POST", url),
            json={"choices": [{"message": {"content": '{"color":"red"}'}}]},
        )

    monkeypatch.setattr(httpx, "post", send)
    from tests.test_vision_api import _photo_bytes

    for _ in range(4):
        result = vision_client_from_settings(cfg).analyze_image(_photo_bytes(), "color")
        assert result["_served_by"] == "secondary-test"
    assert calls == [True, False] * 3 + [False]


def test_text_backup_and_diagnostics(monkeypatch):
    settings = model_api.apply(
        replace(Settings.from_env(), deepseek_api_key="one"),
        {"text_backup": {"base_url": model_api.OPENAI, "model": "backup", "api_key": "two"}},
    )
    pair = workflow_client_from_settings(settings)

    def fail():
        raise LlmUnavailable("offline")

    monkeypatch.setattr(pair.primary, "chat_json", fail)
    monkeypatch.setattr(
        pair.backup,
        "chat_json",
        lambda: ({"ok": True}, LlmCallDiagnostics("backup", "v1", 3, 4, 5, 0)),
    )
    response, info = pair.chat_json()
    assert response["ok"] and info.degraded_reason == "backup_model" and info.provider_attempts == 2
    assert pair.backup.api_key == "two" and pair.primary.api_key == "one"


def test_no_partial_stream_replay():
    async def chunks(message):
        yield "first"
        raise ConnectionError()

    async def read():
        p = SimpleNamespace(base_url="local", model="stream", stream_approved=chunks)
        pair = ModelPair(p, None, "text")
        with pytest.raises(ConnectionError):
            async for chunk in pair.stream_approved("test"):
                assert chunk == "first"

    asyncio.run(read())


def test_role_breakers_are_independent():
    from styleforge.agentic.runtime.agent_runtime import _CountingLlm, _ACTIVE_LLM_AGENT

    calls = []

    def invoke():
        calls.append(1)
        raise LlmUnavailable("offline")

    worker = SimpleNamespace(agent_breakers=Breakers())
    model = _CountingLlm(
        SimpleNamespace(chat_json=invoke), lambda *a: None, lambda *a: None, lambda: 0.5
    )

    def turn():
        for role in ["reviewer"] * 4 + ["planner"]:
            token = _ACTIVE_LLM_AGENT.set(role)
            try:
                with pytest.raises(LlmUnavailable) as raised:
                    model.chat_json()
                if role == "reviewer" and len(calls) == 3 and raised.value.__cause__:
                    assert classify(raised.value).kind == "circuit_open"
            finally:
                _ACTIVE_LLM_AGENT.reset(token)

    run_agent(worker, "request", turn)
    assert len(calls) == 4


def test_slow_provider_uses_backup_inside_deadline():
    gate = Event()
    primary = SimpleNamespace(
        base_url="primary", model="slow", timeout=0.4, analyze_image=lambda: gate.wait(3)
    )
    backup = SimpleNamespace(base_url="backup", model="quick", analyze_image=lambda: {"ok": True})
    try:
        assert ModelPair(primary, backup, "vision").analyze_image()["_served_by"] == "quick"
    finally:
        gate.set()


def test_no_fallback_for_request_rejection():
    denied = LlmUnavailable("denied")
    denied.__cause__ = httpx.HTTPStatusError(
        "denied",
        request=httpx.Request("POST", "https://example.invalid"),
        response=httpx.Response(403),
    )

    def reject():
        raise denied

    primary = SimpleNamespace(base_url="test", model="reject", timeout=1, chat_tools=reject)
    with pytest.raises(LlmUnavailable) as failure:
        ModelPair(primary, None, "text").chat_tools()
    assert failure.value is denied


def test_backup_tool_call():
    primary = SimpleNamespace(
        base_url="test",
        model="tool",
        timeout=1,
        chat_tools=lambda: (_ for _ in ()).throw(ConnectionError()),
    )
    backup = SimpleNamespace(
        base_url="other",
        model="tools",
        chat_tools=lambda: ("text", [], LlmCallDiagnostics("tools", "test", 1, 1, 1, 0)),
    )
    assert ModelPair(primary, backup, "text").chat_tools()[-1].degraded_reason == "backup_model"
