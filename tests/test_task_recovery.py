import importlib
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from styleforge.common import backoff
from styleforge.llm.client import LlmUnavailable, llm_request_deadline
from styleforge.models.task import TaskExecutionInput
from styleforge.repositories import task_recovery as q
from styleforge.repositories.database import database_session, initialize_database
from styleforge.repositories.task_run_repository import start_task_run, finish_task_run
from styleforge.orchestration.task_router import TaskType


def test_backoff_bounds(monkeypatch):
    assert [backoff.delay(i, jitter=False) for i in range(1, 8)] == [0.5, 1, 2, 4, 8, 8, 8]
    sleeps = []
    monkeypatch.setattr(backoff.time, "sleep", sleeps.append)
    err = httpx.HTTPStatusError(
        "rate",
        request=httpx.Request("GET", "https://example.invalid"),
        response=httpx.Response(429, headers={"Retry-After": "6"}),
    )
    with llm_request_deadline(0.1):
        assert not backoff.pause(1, err)
    assert not sleeps and backoff.pause(1, err)
    assert sleeps == [6]


def request(key="one"):
    return TaskExecutionInput(
        user_id="u", request="推荐上衣", idempotency_key=key, allow_external_tools=False
    )


def ready(c):
    c.execute("UPDATE task_recovery SET available_at=now()-interval '1 second'")


def test_interruption_retry_dead_letter(db_dsn):
    initialize_database(db_dsn)
    with database_session(db_dsn) as c:
        ticket = q.begin(c, request())
        token = q.current_ticket.set(ticket)
        try:
            q.checkpoint(c, {"done": [{"step_index": 0}]})
        finally:
            q.current_ticket.reset(token)
        c.execute("UPDATE task_recovery SET updated_at=now()-interval '16 minutes'")
    with database_session(db_dsn) as c:
        q.sweep(c)
        row = q.listing(c, "u")["items"][0]
        assert row["completed_steps"] == 1 and row["fault"] == "interrupted"
        with pytest.raises(HTTPException) as exc:
            q.claim(c, "v", ticket.job_id)
        assert exc.value.status_code == 404
        with pytest.raises(HTTPException):
            q.claim(c, "u", ticket.job_id)
        for i in (2, 3):
            ready(c)
            job, task, state = q.claim(c, "u", ticket.job_id)
            assert job.attempt == i and state["done"] and not task.allow_external_tools
            q.settle(c, job, "network", True)
        assert q.listing(c, "u")["dead"] == 1
        assert q.listing(c, "u")["alert"]
        with pytest.raises(HTTPException):
            q.claim(c, "u", ticket.job_id)
        q.manage(c, "u", ticket.job_id, "requeue")
        assert q.listing(c, "u")["waiting"] == 1
        q.manage(c, "u", ticket.job_id, "dismiss")
        assert not q.listing(c, "u")["items"]


def test_only_one_claim(db_dsn):
    initialize_database(db_dsn)
    with database_session(db_dsn) as c:
        ticket = q.begin(c, request())
        q.settle(c, ticket, "network", True)
        ready(c)

    def claim(_):
        with database_session(db_dsn) as c:
            try:
                q.claim(c, "u", ticket.job_id)
                return 200
            except HTTPException as e:
                return e.status_code

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(claim, [1, 2])) == [200, 409]


def test_alert_and_stale_success(db_dsn):
    initialize_database(db_dsn)
    with database_session(db_dsn) as c:
        for i in range(3):
            q.settle(c, q.begin(c, request(str(i))), "network", True)
        assert q.listing(c, "u")["alert"]
        assert not q.listing(c, "v")["alert"]
        token = q.current_ticket.set(q.begin(c, request()))
        try:
            rid = start_task_run(c, user_id="u", task_type=TaskType.STYLE_ADVICE, request="x")
            finish_task_run(c, run_id=rid, status="completed", context_pack={}, result={})
        finally:
            q.current_ticket.reset(token)
        c.execute(
            "UPDATE task_recovery SET updated_at=now()-interval '16 minutes' WHERE state='running'"
        )
        q.sweep(c)
        assert q.listing(c, "u")["waiting"] == 3
        assert 'state="waiting"} 3' in q.metrics(c)


def test_api_restore_and_replay(db_dsn, monkeypatch):
    monkeypatch.setenv("STYLEFORGE_DATABASE_DSN", db_dsn)
    monkeypatch.delenv("STYLEFORGE_TOKEN_DIGESTS", raising=False)
    sys.modules.pop("styleforge.api", None)
    api = importlib.import_module("styleforge.api")
    calls = []

    def execute(task, session_context):
        calls.append(task)
        if len(calls) == 1:
            raise LlmUnavailable("secret error")
        with database_session(db_dsn) as c:
            run = start_task_run(
                c,
                user_id=task.user_id,
                task_type=TaskType.STYLE_ADVICE,
                request=task.request,
                idempotency_key=task.idempotency_key,
                request_fingerprint=task.request_fingerprint(),
            )
            result = {"summary": "恢复完成"}
            finish_task_run(c, run_id=run, status="completed", context_pack={}, result=result)
        return dict(
            run_id=run,
            user_id="u",
            request=task.request,
            task_type="style_advice",
            status="completed",
            result=result,
        )

    monkeypatch.setattr(api, "get_multi_task_workflow", lambda: SimpleNamespace(execute=execute))
    with TestClient(api.app) as client:
        body = request().model_dump(mode="json")
        assert client.post("/tasks/execute", json=body).status_code == 503
        queue = client.get("/recovery/u")
        assert "secret error" not in queue.text
        item = queue.json()["items"][0]
        assert item["state"] == "waiting"
        job = item["job_id"]
        assert client.post(f"/recovery/v/{job}/retry").status_code == 404
        with database_session(db_dsn) as c:
            ready(c)
        restored = client.post(f"/recovery/u/{job}/retry")
        assert restored.status_code == 200
        assert not client.get("/recovery/u").json()["items"]
        replay = client.post("/tasks/execute", json=body)
        assert replay.json()["run_id"] == restored.json()["run_id"] and len(calls) == 2
        assert "styleforge_recovery_jobs" in client.get("/metrics").text


def test_resume_only_remaining_master_steps(db_dsn):
    from styleforge.repositories.chat_repository import create_chat_session
    from styleforge.orchestration.supervisor import validate_plan, resume_state
    from styleforge.workflow.master_turn import execute_plan
    from styleforge.workflow.task_workflow import _semantic_route_usage, _merge_llm_usage
    from tests.test_master_turn_upgrade import REQUEST, plan

    initialize_database(db_dsn)
    with database_session(db_dsn) as c:
        sid = create_chat_session(c, user_id="u")["session_id"]
        task = TaskExecutionInput(user_id="u", session_id=sid, request=REQUEST)
        ticket = q.begin(c, task)
    seen = []

    def work(child, session_context):
        seen.append(child.request)
        if child.request.startswith("分析") and not resume_state.get():
            raise TimeoutError()
        return {"request": child.request, "status": "completed", "result": {"summary": "ok"}}

    worker = SimpleNamespace(database_path=db_dsn, _execute_scoped=work)
    route = validate_plan(plan(), REQUEST)

    def execute(ticket, task, saved):
        binding = q.current_ticket.set(ticket)
        token = resume_state.set(saved)
        try:
            return execute_plan(worker, task, route, None, _semantic_route_usage, _merge_llm_usage)
        finally:
            resume_state.reset(token)
            q.current_ticket.reset(binding)

    first = execute(ticket, task, None)
    assert first["result"]["degraded"]
    with database_session(db_dsn) as c:
        q.settle(c, ticket, "partial", True)
        ready(c)
        next_ticket, retry, saved = q.claim(c, "u", ticket.job_id)
        assert len(saved["done"]) == 1
    assert execute(next_ticket, retry, saved)["status"] == "completed"
    assert seen.count("推荐通勤穿搭") == 1 and seen.count("分析衣橱缺口") == 2


def test_delivery_failure_after_commit_is_not_requeued(db_dsn):
    initialize_database(db_dsn)
    with database_session(db_dsn) as c:
        ticket = q.begin(c, request())
        token = q.current_ticket.set(ticket)
        try:
            rid = start_task_run(c, user_id="u", task_type=TaskType.STYLE_ADVICE, request="x")
            finish_task_run(c, run_id=rid, status="completed", context_pack={}, result={})
        finally:
            q.current_ticket.reset(token)
        q.settle(c, ticket, "network", True)
        assert not q.listing(c, "u")["items"]


def test_input_privacy_and_session_cleanup(db_dsn):
    from styleforge.repositories.chat_repository import create_chat_session, delete_chat_session

    initialize_database(db_dsn)
    with database_session(db_dsn) as c:
        sid = create_chat_session(c, user_id="u")["session_id"]
        task = TaskExecutionInput(
            user_id="u",
            request="test",
            session_id=sid,
            location_context={"latitude": 11.123456, "longitude": 22.123456},
        )
        ticket = q.begin(c, task)
        q.settle(c, ticket, "access_denied", False)
        data = c.execute("SELECT input_json FROM task_recovery").fetchone()[0]
        assert "latitude" not in data and "location_context" not in data
        assert q.listing(c, "u")["dead"] == 1
        delete_chat_session(c, user_id="u", session_id=sid)
        assert not q.listing(c, "u")["items"]


@pytest.mark.parametrize("method", ["chat_json", "chat_tools"])
def test_model_transport_backoff(monkeypatch, method):
    from tests.llm.test_client import _make_client, _FakeCompletions

    waits = []
    monkeypatch.setattr(backoff.time, "sleep", waits.append)
    monkeypatch.setattr(backoff.random, "uniform", lambda low, high: high)
    calls = []

    def reject(**options):
        calls.append(1)
        raise httpx.ConnectError("simulated")

    transport = _FakeCompletions([])
    transport.create = reject
    client = _make_client(transport)
    payload = {"json_schema": {}} if method == "chat_json" else {"tools": []}
    with pytest.raises(LlmUnavailable):
        getattr(client, method)(system="test", user="test", **payload)
    assert len(calls) == 3 and waits == [0.5, 1]


def test_vision_rate_limit_never_sleeps_past_deadline(monkeypatch):
    from styleforge.vision.vision_client import OpenAiVisionClient, VisionUnavailable

    waits = []
    monkeypatch.setattr(backoff.time, "sleep", waits.append)
    monkeypatch.setattr(
        httpx, "post", lambda url, **kw: httpx.Response(429, request=httpx.Request("POST", url))
    )
    client = OpenAiVisionClient(base_url="https://example.invalid", model="test")
    with llm_request_deadline(0.2), pytest.raises(VisionUnavailable):
        client._request_with_retry({}, {})
    assert not waits
