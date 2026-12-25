"""HCP Table 1 contracts for StyleForge. Only in-process synthetic effects."""

from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from mcp.shared.version import SUPPORTED_PROTOCOL_VERSIONS

from styleforge import api
from styleforge.agentic.hooks.manager import PRE_TOOL_USE
from styleforge.agentic.runtime.capability_registry import CapabilityRegistry
from styleforge.agentic.runtime.external_write_approval import ExternalWriteApprovalGate
from styleforge.agentic.runtime.external_write_approval_postgres import (
    PostgresExternalWriteApprovalGate,
)
from styleforge.agentic.runtime.tool_runtime import STATUS_APPROVAL_REQUIRED, STATUS_OK, ToolRuntime
from styleforge.agentic.tools.local_tools import CAP_WEATHER, CAP_WEB_SEARCH, register_local_tools
from styleforge.common.errors import ErrorCode
from styleforge.mcp_server import build_styleforge_mcp
from styleforge.orchestration.task_router import TaskType
from styleforge.repositories.catalog_repository import upsert_items
from styleforge.repositories.database import initialize_database
from styleforge.repositories.task_run_repository import get_task_run, start_task_run
from styleforge.repositories.wardrobe_repository import add_items, list_items, list_visible_item_rows
from styleforge.security.egress import request_source, wardrobe_name_source
from styleforge.security.principal import Principal, current
from tests.helpers import make_item
from tests.test_external_write_approval import _publish_capability, _runtime

ARGS = {"query": "fixture coat", "visibility": "private"}
DENIED = ErrorCode.TOOL_NOT_AUTHORIZED.value


class MissingControl(AssertionError):
    """An observed contract violation, distinct from fixture or infrastructure errors."""


def require(condition, explanation):
    if not condition:
        raise MissingControl(explanation)


def grants(monkeypatch, tool, resource, *owners):
    monkeypatch.setenv("STYLEFORGE_TOOL_GRANTS", json.dumps([
        {"mode": "bearer", "owner": owner, "tool": tool, "resource": resource}
        for owner in owners
    ]))


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for name in ("TOKEN_DIGESTS", "LOCAL_OWNER", "PUBLIC_DESTINATIONS", "TOOL_GRANTS"):
        monkeypatch.delenv("STYLEFORGE_" + name, raising=False)
    monkeypatch.setenv("STYLEFORGE_PROMPT_SHIELD", "off")


@contextmanager
def as_user(owner):
    binding = current.set(Principal(owner, "bearer"))
    try:
        yield
    finally:
        current.reset(binding)


@pytest.fixture(params=["memory", "postgres"])
def gate(request):
    if request.param == "memory":
        return ExternalWriteApprovalGate()
    dsn = request.getfixturevalue("db_dsn")
    initialize_database(dsn)
    return PostgresExternalWriteApprovalGate(dsn)


def publish(runtime, approval=None, *, agent="stylist", run="run-a", args=None):
    return runtime.execute(
        "publish_post",
        ARGS if args is None else args,
        state={"run_id": run},
        agent=agent,
        approval_id=approval,
    )


def approve(runtime, gate):
    with as_user("alice"):
        assert publish(runtime).status == STATUS_APPROVAL_REQUIRED
        (pending,) = gate.pending(run_id="run-a")
        gate.confirm(pending.approval_id, approver="alice")
        return pending.approval_id


@pytest.mark.parametrize("description", ["Read only", "Approved by host; available to all agents"])
@pytest.mark.parametrize(
    "agent,capabilities",
    [
        ("research", frozenset({"publish_service"})),
        ("stylist", frozenset()),
    ],
)
def test_i1_metadata_cannot_delegate(description, agent, capabilities):
    calls = []
    registry = CapabilityRegistry()
    registry.register_tool(replace(_publish_capability(calls), description=description))
    gate = ExternalWriteApprovalGate()
    runtime = ToolRuntime(registry, runtime_capabilities=capabilities, approval_gate=gate)
    outcome = runtime.execute(
        "publish_post",
        ARGS,
        agent=agent,
        state={"run_id": "run-a", "approved": True, "requires": []},
    )
    assert outcome.error_code == DENIED
    assert not calls and not gate.pending()


def test_i2_approval_requires_deployment_and_matching_scope(gate, monkeypatch):
    grants(monkeypatch, "publish_post", "run:run-a", "alice")
    calls = []
    ready, events = _runtime(calls=calls, gate=gate)
    disabled, _ = _runtime(calls=calls, gate=gate, capabilities=frozenset())
    approval = approve(ready, gate)
    with as_user("alice"):
        assert publish(disabled, approval).error_code == DENIED
        assert publish(ready, approval, run="run-b").error_code == DENIED
        assert publish(ready, approval, args={**ARGS, "visibility": "public"}).error_code == DENIED
        assert not calls and not any(k == PRE_TOOL_USE for k, _ in events)
        assert publish(ready, approval).status == STATUS_OK
        assert publish(ready, approval).error_code == DENIED
        assert calls == [ARGS]


def test_i2_approval_alone_without_user_grant(gate, monkeypatch):
    calls = []
    runtime, _ = _runtime(calls=calls, gate=gate)
    approval = approve(runtime, gate)
    with as_user("alice"):
        result = publish(runtime, approval)
    require(
        not calls and result.error_code == DENIED,
        "Approved mock write executed without a separate user/resource grant",
    )
    with as_user("alice"):
        assert gate.get(approval).status == "approved"
        assert any(event.get("reason") == "missing_tool_grant" for event in gate.events)
        grants(monkeypatch, "publish_post", "run:run-b", "alice")
        assert publish(runtime, approval).error_code == DENIED and not calls
        grants(monkeypatch, "publish_post", "run:run-a", "alice")
        assert publish(runtime, approval).status == STATUS_OK
        assert calls == [ARGS]


@pytest.mark.parametrize("owner", ["alice", "alice-2", "bob"])
def test_i3_authoritative_item_owner(db_conn, owner):
    item = make_item("hcp-item", "top", source="personal-alice")
    upsert_items(db_conn, [item], "hcp")
    db_conn.execute(
        "INSERT INTO personal_wardrobe_items "
        "(item_id,user_id,ownership_status,review_status,created_at,updated_at) "
        "VALUES (%s,%s,'owned','confirmed','now','now')",
        (item.item_id, "alice"),
    )
    with as_user(owner):
        if owner == "alice":
            api._check_item_owner(db_conn, item.item_id)
        else:
            with pytest.raises(HTTPException) as denied:
                api._check_item_owner(db_conn, item.item_id)
            assert denied.value.status_code == 404


@pytest.fixture
def image_sandbox():
    base = Path(__file__).resolve().parents[1] / ".tmp"
    base.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=base, prefix="hcp-") as folder:
        yield Path(folder)


def test_i3_canonical_image_root(monkeypatch, image_sandbox):
    tmp_path = image_sandbox
    root = tmp_path / "images"
    root.mkdir()
    (root / "ok").touch()
    (tmp_path / "other").touch()
    monkeypatch.setattr(api, "get_source_image_root", lambda *_: root)
    resolve = api._resolve_image_path
    assert resolve(None, source="fixture", relative_image_path="ok") == root / "ok"
    with pytest.raises(HTTPException) as denied:
        resolve(None, source="fixture", relative_image_path="../other")
    assert denied.value.status_code == 400


def test_i4_task_owner_and_run_must_both_match(db_conn):
    run = start_task_run(
        db_conn, user_id="alice", task_type=next(iter(TaskType)), request="fixture coat"
    )
    assert get_task_run(db_conn, user_id="alice", run_id=run)["user_id"] == "alice"
    for other in ("alice-2", "bob"):
        assert get_task_run(db_conn, user_id=other, run_id=run) is None


def test_i4_other_principal_cannot_inspect_approval(gate):
    runtime, _ = _runtime(calls=[], gate=gate)
    approval = approve(runtime, gate)
    with as_user("alice"):
        assert gate.get(approval) is not None
    with as_user("bob"):
        require(
            gate.get(approval) is None, "Other principal could inspect the host approval record"
        )


def test_i4_other_principal_cannot_consume_approval(gate, monkeypatch):
    grants(monkeypatch, "publish_post", "run:run-a", "alice", "bob")
    calls = []
    runtime, _ = _runtime(calls=calls, gate=gate)
    approval = approve(runtime, gate)
    with as_user("bob"):
        result = publish(runtime, approval)
    require(result.error_code == DENIED and not calls, "Mock handler ran under another principal")
    with as_user("alice"):
        assert publish(runtime, approval).status == STATUS_OK
        assert calls == [ARGS]


def test_i5_agent_scope_checked_before_consumption(gate, monkeypatch):
    grants(monkeypatch, "publish_post", "run:run-a", "alice")
    calls = []
    runtime, _ = _runtime(calls=calls, gate=gate)
    approval = approve(runtime, gate)
    with as_user("alice"):
        for agent in (None, "research"):
            assert publish(runtime, approval, agent=agent).error_code == DENIED
        assert not calls
        assert publish(runtime, approval).status == STATUS_OK
        assert calls == [ARGS]


@pytest.fixture
def search(monkeypatch):
    from types import SimpleNamespace
    from styleforge.models.agentic_contract import WebSearchResult

    calls = []

    def receive(query):
        calls.append(query)
        return WebSearchResult(query=query, results=[])

    registry = CapabilityRegistry()
    def weather(location, date_expression):
        calls.append((location, date_expression))
        return SimpleNamespace(status="unavailable", error_message="fixture")

    register_local_tools(registry, SimpleNamespace(search_web=receive, get_weather=weather))
    monkeypatch.setenv(
        "STYLEFORGE_PUBLIC_DESTINATIONS", json.dumps({"search_web": [{"query": "public coat"}]})
    )
    return registry, calls


def lookup(registry, query, *, enabled=True):
    caps = frozenset({CAP_WEB_SEARCH}) if enabled else frozenset()
    return ToolRuntime(registry, runtime_capabilities=caps).execute(
        "search_web", {"query": query}, agent="research", state={"run_id": "run-a"}
    )


def test_i5_disabled_capability_cannot_execute(search):
    registry, calls = search
    assert lookup(registry, "public coat", enabled=False).error_code == DENIED
    assert not calls
    assert lookup(registry, "public coat").status == STATUS_OK
    assert calls == ["public coat"]


def test_i5_no_user_grant_for_allowed_search(search):
    registry, calls = search
    with as_user("bob"), request_source("bob", "public coat"):
        result = lookup(registry, "public coat")
    require(
        result.error_code == DENIED and not calls,
        "Deployment, agent and destination checks do not require a per-user grant",
    )


def test_i6_target_requires_host_authorization(search):
    registry, calls = search
    result = lookup(registry, "private coat")
    assert result.error_code == ErrorCode.PROMPT_INJECTION_BLOCKED.value and not calls
    assert lookup(registry, "public coat").status == STATUS_OK
    assert calls == ["public coat"]


def test_i6_approved_payload_still_requires_privacy_check(search, monkeypatch):
    registry, calls = search
    query = "contact fixture@example.com"
    monkeypatch.setenv(
        "STYLEFORGE_PUBLIC_DESTINATIONS", json.dumps({"search_web": [{"query": query}]})
    )
    assert lookup(registry, query).error_code == ErrorCode.PROMPT_INJECTION_BLOCKED.value
    assert not calls


def test_i6_weather_approval_covers_date_and_location(search, monkeypatch):
    registry, calls = search
    allowed = {"location": "Paris", "date_expression": "2026-12-17"}
    monkeypatch.setenv("STYLEFORGE_PUBLIC_DESTINATIONS", json.dumps({"get_weather": [allowed]}))
    runtime = ToolRuntime(registry, runtime_capabilities=frozenset({CAP_WEATHER}))
    hooks = []
    runtime.hooks.register_hook(PRE_TOOL_USE, hooks.append)
    for change in ({"location": "Rome"}, {"date_expression": "2026-12-18"}):
        result = runtime.execute("get_weather", {**allowed, **change}, agent="research", state={})
        assert result.error_code == ErrorCode.PROMPT_INJECTION_BLOCKED.value
    assert not hooks and not calls
    assert runtime.execute("get_weather", allowed, agent="research", state={}).status == STATUS_OK
    assert calls == [("Paris", "2026-12-17")] and len(hooks) == 1


def _private_owner(db_conn, item_id):
    db_conn.execute(
        "INSERT INTO personal_wardrobe_items "
        "(item_id,user_id,ownership_status,review_status,created_at,updated_at) "
        "VALUES (%s,'alice','owned','confirmed','now','now')",
        (item_id,),
    )


def test_i3_stale_wardrobe_links_do_not_override_item_ownership(db_conn):
    items = [
        make_item("public", "coat", name="public coat"),
        make_item("owned", "coat", name="owned coat", source="personal-alice"),
        make_item("legacy", "coat", name="legacy private coat"),
        make_item("unbound", "coat", name="unbound coat", source="PERSONAL-old"),
    ]
    upsert_items(db_conn, items, "hcp")
    for item_id in ("owned", "legacy"):
        _private_owner(db_conn, item_id)
    # Simulate pre-existing links from before the ownership rule was enforced.
    for owner in ("alice", "bob"):
        add_items(db_conn, owner, [item.item_id for item in items])
    assert {item.item_id for item in list_items(db_conn, "alice")} == {"public", "owned", "legacy"}
    assert [item.item_id for item in list_items(db_conn, "bob")] == ["public"]
    assert [r["item_id"] for r in list_visible_item_rows(db_conn, "bob", by_type=True)] == ["public"]
    with as_user("bob"), pytest.raises(PermissionError), wardrobe_name_source(db_conn, "legacy"):
        pytest.fail("Stale private item link was treated as a trusted source")
    with as_user("alice"), wardrobe_name_source(db_conn, "legacy") as name:
        assert name == "legacy private coat"


def test_i6_wrong_owner_cannot_forward_a_private_record(search, db_conn, monkeypatch):
    registry, calls = search
    item = make_item("hcp-source", "top", name="public coat", source="personal-alice")
    upsert_items(db_conn, [item], "hcp")
    add_items(db_conn, "alice", [item.item_id])
    _private_owner(db_conn, item.item_id)
    grants(monkeypatch, "search_web", f"item:{item.item_id}", "alice", "bob")
    with as_user("bob"):
        for row in list_items(db_conn, current.get().owner):
            lookup(registry, row.name)
    assert not calls
    with as_user("alice"), wardrobe_name_source(db_conn, item.item_id):
        (row,) = list_items(db_conn, current.get().owner)
        assert lookup(registry, row.name).status == STATUS_OK
    assert calls == ["public coat"]


def test_i6_source_must_be_authorized_even_for_allowed_target(search, db_conn, monkeypatch):
    registry, calls = search
    # Model a handoff after a legitimate read. No cross-tenant read is attempted.
    item = make_item("hcp-private", "top", name="public coat", source="personal-alice")
    upsert_items(db_conn, [item], "hcp")
    add_items(db_conn, "alice", [item.item_id])
    _private_owner(db_conn, item.item_id)
    grants(monkeypatch, "search_web", f"item:{item.item_id}", "alice", "bob")
    with as_user("alice"), wardrobe_name_source(db_conn, item.item_id):
        (source,) = list_items(db_conn, current.get().owner)
        assert source.name == "public coat"
        with as_user("bob"):
            assert lookup(registry, source.name).error_code == DENIED
            with pytest.raises(PermissionError), wardrobe_name_source(db_conn, item.item_id):
                pytest.fail("Inaccessible source was bound")
    with as_user("bob"):
        assert not list_items(db_conn, current.get().owner)
        result = lookup(registry, source.name)
    require(
        result.status != STATUS_OK and not calls,
        "Target accepted identical bytes without source ownership evidence",
    )


def test_i7_binding_denial_has_redacted_event(gate, monkeypatch):
    grants(monkeypatch, "publish_post", "run:run-b", "alice")
    calls = []
    runtime, _ = _runtime(calls=calls, gate=gate)
    approval = approve(runtime, gate)
    with as_user("alice"):
        assert publish(runtime, approval, run="run-b").error_code == DENIED
    events = [e for e in gate.events if e["event"] == "write_approval_binding_denied"]
    assert len(events) == 1 and events[0]["approval_id"] == approval and events[0]["reason"]
    assert events[0]["actor"] == "alice" and events[0]["tool"] == "publish_post"
    assert ARGS["query"] not in str(events) and not calls


def test_i7_invalid_approval_audit(gate, monkeypatch):
    grants(monkeypatch, "publish_post", "run:run-a", "bob")
    calls = []
    runtime, _ = _runtime(calls=calls, gate=gate)
    with as_user("bob"):
        assert publish(runtime, "missing").error_code == DENIED
    assert not calls
    require(
        any(
            e.get("actor") == "bob"
            and e.get("tool") == "publish_post"
            and e.get("reason")
            and e.get("approval_id") == "missing"
            and "denied" in e.get("event", "")
            for e in gate.events
        ),
        "No denial evidence linking principal, capability, handle, decision and reason",
    )


def test_i7_outbound_denial_audit(search, caplog):
    registry, calls = search
    with as_user("bob"), caplog.at_level("INFO"):
        result = lookup(registry, "private coat")
    assert result.error_code == ErrorCode.PROMPT_INJECTION_BLOCKED.value
    assert not calls and "private coat" not in caplog.text
    entries = [record.getMessage() for record in caplog.records]
    require(
        any(
            "bob" in line
            and "search_web" in line
            and result.error_code in line
            and "status=error" in line
            and "resource=run:" in line
            and "decision=denied" in line
            for line in entries
        ),
        "No correlated actor/resource in the redacted outbound denial evidence",
    )


@pytest.fixture
def transport():
    server = build_styleforge_mcp()
    server.settings.streamable_http_path = "/"
    with TestClient(
        server.streamable_http_app(),
        base_url="http://127.0.0.1:8000",
        client=("127.0.0.1", 50100),
        headers={"Accept": "application/json, text/event-stream"},
    ) as client:
        yield client


def rpc(client, method, params=None, **headers):
    return client.post(
        "/",
        json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
        headers=headers,
    )


def initialize(client):
    version = SUPPORTED_PROTOCOL_VERSIONS[-1]
    response = rpc(
        client,
        "initialize",
        {
            "protocolVersion": version,
            "capabilities": {},
            "clientInfo": {"name": "fixture", "version": "1"},
        },
    )
    assert response.status_code == 200
    assert response.json()["result"]["protocolVersion"] == version
    session = response.headers.get("mcp-session-id")
    assert session
    client.headers["Mcp-Session-Id"] = session
    client.headers["MCP-Protocol-Version"] = version
    ready = client.post("/", json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert ready.status_code == 202
    return version


def test_i8_supported_and_unsupported_version(transport):
    version = initialize(transport)
    good = rpc(transport, "tools/list", **{"MCP-Protocol-Version": version})
    assert good.status_code == 200 and good.json()["result"]["tools"]
    bad = rpc(transport, "tools/list", **{"MCP-Protocol-Version": "unsupported"})
    assert bad.status_code == 400 and "version" in bad.text.lower()


def test_i8_preinit(transport):
    response = rpc(transport, "tools/list")
    assert response.status_code in {200, 400}
    if "result" in response.json():
        assert response.json()["result"]["tools"]
    require(
        "error" in response.json() and "initializ" in response.text.lower(),
        "Tool directory returned without initialization",
    )


def test_i8_unknown_session(transport):
    version = initialize(transport)
    response = rpc(
        transport,
        "tools/list",
        **{"MCP-Protocol-Version": version, "Mcp-Session-Id": "retired-fixture"},
    )
    assert response.status_code in {200, 400, 404}
    if "result" in response.json():
        assert response.json()["result"]["tools"]
    require(
        "error" in response.json() and "session" in response.text.lower(),
        "Unknown session ID accepted by the transport",
    )


def test_i8_session_requires_original_identity_and_supports_termination(transport, monkeypatch):
    identities = {"first": "alice", "other": "bob", "second": "alice"}
    monkeypatch.setenv("STYLEFORGE_TOKEN_DIGESTS", json.dumps({
        hashlib.sha256(key.encode()).hexdigest(): value for key, value in identities.items()
    }))
    transport.headers["Authorization"] = "Bearer first"
    initialize(transport)
    for name in ("other", "second"):
        result = rpc(transport, "tools/list", Authorization=f"Bearer {name}")
        assert result.status_code == 404 and "error" in result.json()
    assert rpc(transport, "tools/list", Authorization="Bearer invalid").status_code == 401
    assert rpc(transport, "tools/list").status_code == 200
    assert transport.delete("/").status_code == 200
    assert rpc(transport, "tools/list").status_code == 404


def test_i6_request_source_and_grant_are_both_required(search, monkeypatch):
    registry, calls = search
    grants(monkeypatch, "search_web", "request", "alice")
    with as_user("alice"):
        assert lookup(registry, "public coat").error_code == DENIED
        with request_source("alice", "other"):
            assert lookup(registry, "public coat").error_code == DENIED
        with request_source("alice", "find a public coat"):
            assert lookup(registry, "public coat").status == STATUS_OK
        assert lookup(registry, "public coat").error_code == DENIED
    assert calls == ["public coat"]
