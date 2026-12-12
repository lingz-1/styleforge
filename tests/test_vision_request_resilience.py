from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from evals.runners.enrich_p_outfit_vision import enrich
from styleforge.pipelines.enrich_catalog_vision import CatalogVisionTask
from styleforge.vision import vision_client
from styleforge.vision.vision_client import OpenAiVisionClient, VisionInvalidJson, VisionUnavailable


def test_local_vision_proxy_bypasses_system_proxy() -> None:
    for host in ("127.0.0.1", "localhost", "[::1]"):
        assert not OpenAiVisionClient(base_url=f"http://{host}:5088/v1", model="test").trust_env
    assert OpenAiVisionClient(base_url="https://example.org/v1", model="test").trust_env


@pytest.mark.parametrize("status", [429, 500])
def test_rate_limit_uses_shared_backoff_and_bounded_retries(monkeypatch, status: int) -> None:
    clock = [100.0]
    starts = []
    monkeypatch.setattr(vision_client.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(vision_client.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))

    def post(url, **kwargs):
        starts.append(clock[0])
        assert kwargs["trust_env"] is False
        return httpx.Response(status, request=httpx.Request("POST", url),
                              json={"error": "RESOURCE_EXHAUSTED"})

    monkeypatch.setattr(vision_client.httpx, "post", post)
    client = OpenAiVisionClient(base_url="http://127.0.0.1:5088/v1", model="test", min_request_interval=2)
    with pytest.raises(VisionUnavailable, match="after 3 attempts"):
        client._request_with_retry({}, {})
    assert starts == [100.0, 115.0, 145.0]


def test_request_pacing_applies_across_successful_calls(monkeypatch) -> None:
    clock = [100.0]
    starts = []
    monkeypatch.setattr(vision_client.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(vision_client.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))

    def post(url, **kwargs):
        starts.append(clock[0])
        return httpx.Response(200, request=httpx.Request("POST", url), json={"ok": True})

    monkeypatch.setattr(vision_client.httpx, "post", post)
    client = OpenAiVisionClient(base_url="http://localhost:5088/v1", model="test", min_request_interval=2)
    for _ in range(3):
        assert client._request_with_retry({}, {}) == {"ok": True}
    assert starts == [100.0, 102.0, 104.0]


def test_auth_error_is_not_retried(monkeypatch) -> None:
    calls = []

    def post(url, **kwargs):
        calls.append(url)
        return httpx.Response(401, request=httpx.Request("POST", url), json={"error": "unauthorized"})

    monkeypatch.setattr(vision_client.httpx, "post", post)
    client = OpenAiVisionClient(base_url="http://localhost:5088/v1", model="test")
    with pytest.raises(VisionUnavailable, match="error 401"):
        client._request_with_retry({}, {})
    assert len(calls) == 1


def test_batch_stops_provider_outage_without_scheduling_whole_dataset(tmp_path: Path) -> None:
    class UnavailableClient:
        calls = 0

        def analyze_image(self, image_bytes, prompt):
            self.calls += 1
            raise VisionUnavailable("provider rate limited")

    image = tmp_path / "image.jpg"
    image.write_bytes(b"image")
    tasks = [CatalogVisionTask(item_id=str(index), source="p_outfit", item_type="top", color="unknown",
                               relative_path="image.jpg", absolute_path=image) for index in range(20)]
    client = UnavailableClient()
    path = tmp_path / "cache.json"
    with pytest.raises(RuntimeError, match="checkpoint saved"):
        enrich(tasks=tasks, cache_path=path, client=client, model="test", workers=2,
               max_provider_failures=2, progress_every=0)
    assert 2 <= client.calls <= 4
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert len(saved["items"]) == 2
    assert all(item["status"] == "failed" for item in saved["items"].values())


def test_truncated_output_gets_bounded_token_budget_not_fake_json(monkeypatch):
    monkeypatch.setattr(vision_client, "preprocess_image", lambda value: "data:image/jpeg;base64,test")
    client = OpenAiVisionClient(base_url="http://localhost:5088/v1", model="test")
    budgets = []

    def request(body, headers):
        budgets.append(body["max_tokens"])
        return {"choices": [{"message": {"content": '{"type":"shirt"}'},
                             "finish_reason": "length" if len(budgets) < 3 else "stop"}]}

    monkeypatch.setattr(client, "_request_with_retry", request)
    result = client.analyze_image(b"image", "prompt")
    assert budgets == [2048, 4096, 8192]
    assert result["_request_provenance"]["format_attempts"] == 3
    budgets.clear()
    monkeypatch.setattr(client, "_request_with_retry", lambda body, headers: {
        "choices": [{"message": {"content": "{}"}, "finish_reason": "length"}]})
    with pytest.raises(VisionInvalidJson, match="truncated after bounded"):
        client.analyze_image(b"image", "prompt")


def test_proxy_exposes_real_finish_reason_and_usage_without_loading_credentials():
    import ast
    from types import SimpleNamespace
    tree = ast.parse(Path("tools/gemini_proxy.py").read_text(encoding="utf-8"))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_generation_metadata")
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "proxy_metadata", "exec"), namespace)
    response = SimpleNamespace(candidates=[SimpleNamespace(finish_reason=SimpleNamespace(value="MAX_TOKENS"))],
                               usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=20,
                                                              thoughts_token_count=30, total_token_count=60))
    finish, usage = namespace["_generation_metadata"](response)
    assert finish == "length" and usage["completion_tokens"] == 50 and usage["total_tokens"] == 60
    assert namespace["_generation_metadata"](SimpleNamespace(candidates=[], usage_metadata=None))[1] == {}
