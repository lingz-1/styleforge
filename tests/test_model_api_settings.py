import importlib
import json
import os
import sys
import httpx
import pytest
from fastapi.testclient import TestClient
from styleforge.core import model_api as m
from styleforge.vision.vision_client import vision_client_from_settings


@pytest.fixture
def configured(db_dsn, tmp_path, monkeypatch):
    monkeypatch.setenv("STYLEFORGE_DATABASE_DSN", db_dsn)
    monkeypatch.setenv("STYLEFORGE_MODEL_SETTINGS_PATH", str(tmp_path / "settings"))
    monkeypatch.setenv("STYLEFORGE_VISION_BASE_URL", "http://127.0.0.1:5088/v1")
    monkeypatch.setenv("STYLEFORGE_VISION_API_KEY", "old-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("STYLEFORGE_TOKEN_DIGESTS", raising=False)
    sys.modules.pop("styleforge.api", None)
    api = importlib.import_module("styleforge.api")
    with TestClient(api.app, headers={"X-StyleForge-Settings": "1"}) as client:
        yield api, client
    sys.modules.pop("styleforge.api", None)


path = "/settings/models"
payload = dict(kind="vision", base_url=m.OPENAI, model="gpt-4o-mini", api_key="new-api-secret")


def test_switch_and_reset(configured, monkeypatch):
    api, c = configured
    before = c.get(path)
    assert before.status_code == 200 and "old-key" not in before.text
    assert c.put(path, json={**payload, "api_key": ""}).status_code == 422
    assert c.put(path, json={**payload, "base_url": "https://other.example/v1"}).status_code == 422
    assert not m.read()

    def send(url, **kwargs):
        assert url == m.OPENAI + "/chat/completions"
        assert kwargs["headers"]["Authorization"] == "Bearer new-api-secret"
        body = kwargs["json"]
        assert "thinking_budget" not in body
        assert body["messages"][1]["content"][0]["image_url"]["url"].startswith("data:image/")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"color":"red"}'}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", send)
    assert c.post(path + "/test", json=payload).json() == {"ok": True}
    assert not m.read()
    saved = c.put(path, json=payload)
    assert saved.status_code == 200 and "new-api-secret" not in saved.text
    assert saved.json()["vision"]["custom"]
    assert api.settings.deepseek_model == api._model_defaults.deepseek_model
    if os.name == "nt":
        import base64

        assert b"new-api-secret" not in base64.b64decode(m._path().read_bytes())
    reloaded = m.apply(api._model_defaults, m.read())
    assert vision_client_from_settings(reloaded).api_key == "new-api-secret"
    assert c.post(path + "/test", json={**payload, "api_key": ""}).status_code == 200
    assert c.delete(path + "/vision").json()["vision"] == before.json()["vision"]
    assert not m._path().exists()


def test_local_access_and_failure(configured, monkeypatch):
    api, c = configured
    assert c.get(path, headers={"Origin": "https://example.org"}).status_code == 403
    assert c.put(path, json=payload, headers={"X-StyleForge-Settings": ""}).status_code == 403

    def fail(*args):
        raise RuntimeError("new-api-secret")

    monkeypatch.setattr(m, "probe", fail)
    result = c.post(path + "/test", json=payload)
    assert result.status_code == 502 and "new-api-secret" not in result.text
    assert not m.read()
    monkeypatch.setenv("STYLEFORGE_TOKEN_DIGESTS", json.dumps({"a" * 64: "one"}))
    assert c.put(path, json=payload).status_code == 401


def test_text_and_vision_separate(configured, monkeypatch):
    api, c = configured
    monkeypatch.setenv("OPENAI_API_KEY", "server-only")
    saved = c.put(path, json={**payload, "kind": "text", "api_key": ""})
    assert saved.status_code == 200 and "server-only" not in saved.text
    assert api.settings.deepseek_api_key == "server-only"
    assert api.settings.vision_api_key == "old-key"
    assert c.put(path, json=payload).status_code == 200
    assert c.delete(path + "/vision").json()["text"]["custom"]
    assert c.delete(path + "/text").status_code == 200


def test_backup_selection_and_reset(configured):
    api,c=configured
    backup={**payload,"kind":"vision_backup"}
    result=c.put(path,json=backup)
    assert result.status_code==200 and "new-api-secret" not in result.text
    assert result.json()["vision_backup"]["custom"]
    assert api.settings.vision_api_key=="old-key"
    assert api.settings.vision_backup[-1]=="new-api-secret"
    assert c.put(path,json=payload).status_code==422
    assert c.delete(path+"/vision_backup").status_code==200
    assert api.settings.vision_backup is None
