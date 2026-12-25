"""HTTP end-to-end for an extended task through the Multi-Agent Harness.

The extension task types execute the bounded Extension chain, so the scripted model here
mirrors ``test_agentic_extension_primary``: one READY turn,
a closing ``chat_json`` draft that satisfies the ``style_advice`` contract, and
the post-run memory extraction.
"""

from __future__ import annotations

import importlib
import json
import sys
import pytest
from pathlib import Path

from fastapi.testclient import TestClient

from styleforge.repositories.catalog_repository import upsert_items
from styleforge.repositories.database import database_session, initialize_database
from styleforge.repositories.wardrobe_repository import add_items
from styleforge.orchestration.semantic_router import LlmTaskRouter
from styleforge.workflow.task_workflow import MultiTaskWorkflow

from tests.helpers import make_item
from tests.llm.fake_llm import FakeLlm


@pytest.mark.parametrize("stream_first", [False, True])
def test_execute_and_read_extended_task_over_http(
    db_dsn: str,
    monkeypatch,
    stream_first: bool,
) -> None:
    database_path = db_dsn
    monkeypatch.setenv("STYLEFORGE_DATABASE_DSN", database_path)
    # This test verifies the MCP-backed weather health contract, so it must not
    # inherit service-disable flags from the surrounding CI environment.
    monkeypatch.setenv("STYLEFORGE_WEATHER_ENABLED", "true")
    monkeypatch.setenv("STYLEFORGE_MCP_ENABLED", "true")
    monkeypatch.setenv("STYLEFORGE_MCP_WEATHER_ENABLED", "true")
    sys.modules.pop("styleforge.api", None)
    api = importlib.import_module("styleforge.api")

    initialize_database(database_path)
    items = [
        make_item("shirt", "top", "White shirt", "white"),
        make_item("jeans", "pants", "Blue jeans", "blue"),
        make_item("boots", "shoes", "Brown ankle boots", "brown"),
    ]
    with database_session(database_path) as connection:
        upsert_items(connection, items, "test")
        add_items(connection, "api-user", [item.item_id for item in items])

    llm = FakeLlm(
        [
            {
                "task_type": "style_advice",
                "goal": "获得 American Vintage 风格建议",
                "confidence": 0.98,
                "reason": "用户询问一种风格的穿法",
                "target_slot": "",
            },
            {
                "user_intent": {
                    "message": "American Vintage 风格应该怎么穿？",
                    "goal": "获得 American Vintage 风格建议",
                    "requirements": [],
                },
                "status": "completed",
                "summary": "用已有衬衫和牛仔裤落实风格",
                "result": {
                    "status": "completed",
                    "knowledge_type": "style",
                    "title": "American Vintage 美式复古",
                    "summary": "以衣橱基础单品建立复古层次。",
                    "principles": [
                        {
                            "title": "层次",
                            "section": "风格建议",
                            "content": "用基础单品控制复古元素数量。",
                            "description": "以衬衫叠穿或内搭形式建立层次。",
                        }
                    ],
                    "wardrobe_matches": [{"item_id": "shirt", "name": "White shirt"}],
                    "sample_outfits": [{"outfit_id": "style-look", "item_ids": ["shirt", "jeans", "boots"],
                                        "reasoning": "以衬衫、牛仔裤与短靴形成完整复古组合。"}],
                    "evidence": [{"source_id": "style-american-vintage"}],
                    "limitations": [],
                },
            },
            # Successful execute also runs one memory-extraction call.
            {"evidence": []},
        ]
    )
    workflow = MultiTaskWorkflow(
        database_path=database_path,
        knowledge_root=Path("knowledge"),
        llm_client=llm,
        semantic_router=LlmTaskRouter(llm),

    )
    monkeypatch.setattr(api, "get_multi_task_workflow", lambda: workflow)

    with TestClient(api.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["extension_prompt_version"] == "extension-graph-v1"
        assert health.json()["outfit_recommend_result_schema"] == (
            "styleforge.outfit-recommend-result.v1"
        )
        assert health.json()["api_started_at"]
        assert health.json()["weather"]["provider"] == "mcp-fetch+open-meteo"
        assert health.json()["weather"]["enabled"] is True
        assert health.json()["weather"]["mcp_primary"] is True
        assert health.json()["mcp"]["server"]["endpoint"] == "/mcp/"
        assert len(health.json()["mcp"]["server"]["tools"]) == 5
        assert {
            "official-fetch",
            "official-time",
        }.issubset(
            {server["name"] for server in health.json()["mcp"]["client"]["servers"]}
        )
        assert health.json()["database"] == {
            "backend": "postgresql",
            "status": "connected",
        }
        retrieval_health = health.json()["wardrobe_retrieval"]
        assert retrieval_health["strategy"] == (
            "fashionclip_hybrid_with_keyword_fallback"
        )
        assert "semantic_artifacts_available" in retrieval_health
        assert "model_loaded" in retrieval_health
        assert database_path not in str(health.json())

        if stream_first:
            calls = []

            async def provider(message):
                calls.append(message)
                yield message[:3]
                raise TimeoutError("private")

            monkeypatch.delenv("STYLEFORGE_NATIVE_ANSWER_STREAM", raising=False)
            from types import SimpleNamespace
            monkeypatch.setattr(api, "llm_client_from_settings",
                                lambda _: SimpleNamespace(stream_approved=provider))
            assert api._public_stream_provider(False) is None
            request = {"user_id": "api-user", "request": "American Vintage 风格应该怎么穿？",
                       "idempotency_key": "extended-task-1"}
            for attempt in range(2):
                streamed = client.post("/tasks/execute/stream?native_stream=true", json=request)
                assert streamed.headers["content-type"].startswith("text/event-stream")
                frames = streamed.text.strip().split("\n\n")
                assert "event: result" in frames[-1], frames[-1]
                public = json.loads(frames[-1].split("data: ", 1)[1])
                assert not {"trace", "context_pack", "diagnostics", "agentic_outcome"} & public.keys()
                text = "".join(json.loads(frame.split("data: ", 1)[1])
                               for frame in frames if "event: delta" in frame)
                assert text == public["result"]["summary"]
                assert calls == [text]
                recovered = client.get("/task-requests/api-user/extended-task-1?public_only=true")
                assert recovered.json()["response"] == public
                if attempt == 0:
                    # Includes memory extraction, which is outside foreground usage.
                    calls_after_execution = llm.call_count
                else:
                    assert llm.call_count == calls_after_execution

        response = client.post(
            "/tasks/execute",
            json={
                "user_id": "api-user",
                "request": "American Vintage 风格应该怎么穿？",
                "idempotency_key": "extended-task-1",
            },
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["task_type"] == "style_advice"
        assert payload["status"] == "completed"
        assert payload["selected_subgraph"] == "agentic_harness"
        assert payload["result"]["evidence"]
        # One semantic routing call plus one direct semantic closing call.
        assert payload["llm_call_count"] == 2
        assert payload["semantic_intent"]["goal"] == "获得 American Vintage 风格建议"

        calls_before_replay = llm.call_count
        replay = client.post(
            "/tasks/execute",
            json={
                "user_id": "api-user",
                "request": "American Vintage 风格应该怎么穿？",
                "idempotency_key": "extended-task-1",
            },
        )
        assert replay.status_code == 200
        assert replay.json() == payload
        for changed in ({"item_id": "another"}, {"session_id": "another"},
                        {"max_results": 1}):
            conflict = client.post("/tasks/execute", json={
                "user_id": "api-user", "request": "American Vintage 风格应该怎么穿？",
                "idempotency_key": "extended-task-1", **changed,
            })
            assert conflict.status_code == 409
        assert llm.call_count == calls_before_replay

        stored = client.get(f"/tasks/api-user/{payload['run_id']}")
        assert stored.status_code == 200
        assert stored.json()["result"]["title"] == payload["result"]["title"]
        assert stored.json()["diagnostics"] == payload["diagnostics"]

        missing = client.get(f"/tasks/other-user/{payload['run_id']}")
        assert missing.status_code == 404
