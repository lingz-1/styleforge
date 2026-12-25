"""Local model overrides. Store secrets only on the API host."""

import base64
import ctypes
import io
import json
import os
import tempfile
from dataclasses import replace
from pathlib import Path
from threading import RLock
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from styleforge.core.config import WORKSPACE_ROOT

OPENAI = "https://api.openai.com/v1"
PATH = WORKSPACE_ROOT / ".env.model-api.json"
LOCK = RLock()


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    kind: Literal["vision", "text", "vision_backup", "text_backup"]
    base_url: str = Field(min_length=1, max_length=300)
    model: str = Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_./:-]+$")
    api_key: SecretStr = Field(default=SecretStr(""), max_length=4096)
    clear_key: bool = False


def _protect(data, encrypt):
    if os.name != "nt":
        return data
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("data", ctypes.c_void_p)]

    buffer = ctypes.create_string_buffer(data)
    src = Blob(len(data), ctypes.addressof(buffer))
    dst = Blob()
    api = ctypes.windll.crypt32
    fn = api.CryptProtectData if encrypt else api.CryptUnprotectData
    if not fn(ctypes.byref(src), None, None, None, None, 1, ctypes.byref(dst)):
        raise OSError("Unable to access local model settings")
    try:
        return ctypes.string_at(dst.data, dst.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(dst.data))


def _path():
    return Path(os.getenv("STYLEFORGE_MODEL_SETTINGS_PATH") or PATH)


def read():
    path = _path()
    if not path.exists():
        return {}
    return json.loads(_protect(base64.b64decode(path.read_bytes()), False))


def write(data):
    path = _path()
    if not data:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    content = base64.b64encode(_protect(json.dumps(data).encode(), True))
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".env.model-")
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(content)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def endpoints(defaults):
    options = [
        OPENAI,
        defaults.vision_base_url,
        defaults.deepseek_base_url,
        *os.getenv("STYLEFORGE_MODEL_ENDPOINTS", "").split(","),
    ]
    allowed = []
    for raw in options:
        url = raw.strip().rstrip("/")
        parsed = urlsplit(url)
        if (
            not parsed.hostname
            or parsed.username is not None
            or parsed.query
            or parsed.fragment
            or "\\" in url
            or any(i.isspace() for i in url)
        ):
            continue
        if parsed.scheme == "https" or (
            parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
        ):
            allowed.append(url)
    return list(dict.fromkeys(allowed))


def config(settings, kind):
    if kind.endswith("_backup"):
        return dict(zip(("base_url", "model", "api_key"), getattr(settings, kind) or ("", "", "")))
    prefix = "vision" if kind == "vision" else "deepseek"
    return {key: getattr(settings, prefix + "_" + key) for key in ["base_url", "model", "api_key"]}


def select(defaults, current, request):
    url = request.base_url.rstrip("/")
    if url not in endpoints(defaults):
        raise ValueError("请选择服务端已允许的地址")
    key = request.api_key.get_secret_value().strip()
    if key and (request.clear_key or not key.isascii() or not key.isprintable() or " " in key):
        raise ValueError("API Key 格式不正确")
    previous = config(current, request.kind)
    if not key and not request.clear_key and url == previous["base_url"].rstrip("/"):
        key = previous["api_key"]
    if not key and not request.clear_key and url == OPENAI:
        key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key and (request.kind.startswith("text") or url == OPENAI):
        raise ValueError("请填写该服务对应的 API Key")
    return {"base_url": url, "model": request.model, "api_key": key}


def apply(defaults, data):
    settings = defaults
    for kind, values in data.items():
        if values["base_url"] not in endpoints(defaults):
            raise ValueError("已保存的服务地址不在允许列表中")
        if kind in ("vision_backup", "text_backup"):
            settings = replace(
                settings, **{kind: tuple(values[k] for k in ("base_url", "model", "api_key"))}
            )
            continue
        prefix = "vision" if kind == "vision" else "deepseek"
        updates = {prefix + "_" + k: values[k] for k in ("base_url", "model", "api_key")}
        updates["vision_enabled" if kind == "vision" else "llm_enabled"] = True
        settings = replace(settings, **updates)
    return settings


def describe(defaults, settings, data):
    out = {
        "endpoints": endpoints(defaults),
        "openai_key": bool(os.getenv("OPENAI_API_KEY", "").strip()),
    }
    for kind in ("vision", "text", "vision_backup", "text_backup"):
        values = config(settings, kind)
        out[kind] = {
            "base_url": values["base_url"].rstrip("/")
            if values["base_url"].rstrip("/") in out["endpoints"]
            else "",
            "model": values["model"],
            "has_key": bool(values["api_key"]),
            "custom": kind in data,
        }
    return out


def probe(settings, kind):
    settings = replace(settings, vision_backup=None, text_backup=None)
    if kind == "vision":
        from PIL import Image
        from styleforge.vision.vision_client import vision_client_from_settings

        buf = io.BytesIO()
        Image.new("RGB", (96, 96), (230, 12, 12)).save(buf, "PNG")
        client = vision_client_from_settings(
            replace(settings, vision_max_retries=0, vision_timeout=25, vision_max_tokens=512)
        )
        answer = client.analyze_image(
            buf.getvalue(),
            'Identify the dominant color in English. Return only JSON {"color":"..."}',
        )
        return str(answer.get("color", "")).strip().lower() == "red"
    from styleforge.llm.client import workflow_client_from_settings

    client = workflow_client_from_settings(
        replace(settings, deepseek_max_retries=0, deepseek_timeout=25)
    )
    result, _ = client.chat_json(
        system="Respond only with JSON.",
        user='Return {"ok":true}',
        json_schema={
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
        },
    )
    return result.get("ok") is True
