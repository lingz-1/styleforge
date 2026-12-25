"""Multi-modal clothing-image analysis over an OpenAI-compatible endpoint.

The backend uses ``/v1/chat/completions``. The image is embedded as a base64
data URL inside an ``image_url`` content block, and the model is asked to
return a strict JSON object. By default the endpoint is the local
``tools/gemini_proxy.py`` (an OpenAI-compatible proxy in front of Vertex
Gemini), but any compatible endpoint can be configured via
``STYLEFORGE_VISION_BASE_URL``.
"""

from __future__ import annotations

import base64
import io
import json
import time
from threading import Lock
from urllib.parse import urlsplit
from typing import Any, Protocol

import httpx
from PIL import Image, ImageOps

from styleforge.core.config import Settings


class VisionUnavailable(Exception):
    """Provider, network, auth, rate-limit, or 5xx failure (after retries)."""


class VisionInvalidJson(Exception):
    """Provider returned text that cannot be parsed as JSON."""


def _preprocess_image(image_bytes: bytes, *, max_dimension: int) -> str:
    """Normalize an uploaded image to a JPEG base64 data URL for the vision API.

    Mirrors the reference ``_preprocess_image``: EXIF transpose, RGB, capped at
    512x512, JPEG q85. The small payload keeps proxy latency low.
    """
    with Image.open(io.BytesIO(image_bytes)) as img:
        if img.mode != "RGB":
            img = img.convert("RGB")
        img = ImageOps.exif_transpose(img)
        img.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=85)
        raw = buffer.getvalue()
    encoded = base64.b64encode(raw).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def preprocess_image(image_bytes: bytes) -> str:
    """Normalize one catalog-recognition image to a compact data URL."""

    return _preprocess_image(image_bytes, max_dimension=512)


class VisionClient(Protocol):
    """The call surface the API and services depend on (fake-able in tests)."""

    def analyze_image(self, image_bytes: bytes, prompt: str) -> dict[str, Any]: ...

    def analyze_images(
        self,
        images: list[tuple[str, bytes]],
        prompt: str,
        *,
        user_text: str = "",
    ) -> dict[str, Any]: ...


class OpenAiVisionClient:
    """OpenAI-compatible vision client backed by httpx."""

    name = "vision.analyze_clothing"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout: float = 120.0,
        max_retries: int = 2,
        max_tokens: int = 2048,
        thinking_budget: int | None = 2048,
        min_request_interval: float = 0.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_tokens = max_tokens
        self.thinking_budget = thinking_budget
        # Local model proxies must not be routed through OS/global HTTP proxies.
        self.trust_env = urlsplit(self.base_url).hostname not in {"127.0.0.1", "localhost", "::1"}
        self.min_request_interval = max(0.0, min_request_interval)
        self._request_lock = Lock()
        self._next_request_at = 0.0

    def _pace_request(self) -> None:
        if self.min_request_interval <= 0:
            return
        with self._request_lock:
            delay = self._next_request_at - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._next_request_at = time.monotonic() + self.min_request_interval

    def analyze_image(self, image_bytes: bytes, prompt: str) -> dict[str, Any]:
        data_url = preprocess_image(image_bytes)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": data_url},
                    }
                ],
            },
        ]
        return self._analyze_messages(messages)

    def analyze_images(
        self,
        images: list[tuple[str, bytes]],
        prompt: str,
        *,
        user_text: str = "",
    ) -> dict[str, Any]:
        """Analyze a bounded labeled image slate in one provider call."""

        if not images:
            raise ValueError("analyze_images requires at least one image")
        content: list[dict[str, Any]] = []
        if user_text.strip():
            content.append({"type": "text", "text": user_text.strip()})
        for label, image_bytes in images:
            content.extend(
                [
                    {"type": "text", "text": str(label)[:120]},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": _preprocess_image(
                                image_bytes,
                                max_dimension=1536,
                            )
                        },
                    },
                ]
            )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": content},
        ]
        return self._analyze_messages(messages)

    def _analyze_messages(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        request_body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "max_tokens": self.max_tokens,
            "temperature": 0.2,
        }
        if self.thinking_budget is not None:
            request_body["thinking_budget"] = max(0, int(self.thinking_budget))
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        for format_attempt in range(3):
            raw = self._request_with_retry(request_body, headers)
            text = self._extract_text(raw)
            finish = raw.get("choices", [{}])[0].get("finish_reason")
            # Gemini may spend part of the output budget on thinking. Never
            # accept a truncated object, even if a partial prefix parses.
            if finish == "length":
                if format_attempt < 2:
                    request_body["max_tokens"] *= 2
                    continue
                raise VisionInvalidJson("Vision output truncated after bounded token-budget retries")
            try:
                result = json.loads(self._extract_json_object(text))
            except (json.JSONDecodeError, TypeError) as error:
                raise VisionInvalidJson(f"Vision model returned non-JSON output: {error}") from error
            if not isinstance(result, dict):
                raise VisionInvalidJson("Vision model returned a non-object JSON value")
            result["_request_provenance"] = {"max_tokens": request_body["max_tokens"],
                                             "format_attempts": format_attempt + 1,
                                             "finish_reason": finish, "usage": raw.get("usage", {})}
            return result
        raise VisionInvalidJson("Vision output did not complete")

    @staticmethod
    def _extract_json_object(text: str) -> str:
        """Pull the JSON object out of the model's raw text.

        Gemini commonly wraps the JSON in a markdown code fence
        (`````json ... ````), which ``json.loads`` rejects verbatim. Strip the
        fence and any prose, then fall back to the outermost brace-delimited
        block so a stray sentence never breaks the parse.
        """
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            if cleaned.startswith("json"):
                cleaned = cleaned[4:]
            cleaned = cleaned.strip()
        if cleaned.startswith("{"):
            return cleaned
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end < start:
            return cleaned
        return cleaned[start : end + 1]

    def _request_with_retry(
        self, request_body: dict[str, Any], headers: dict[str, str]
    ) -> dict[str, Any]:
        from styleforge.common.resilience import check_active
        from styleforge.llm.client import _REQUEST_DEADLINE
        deadline = _REQUEST_DEADLINE.get()
        last_error: Exception | None = None
        last_provider_detail = ""
        for attempt in range(self.max_retries + 1):
            rate_limited = False
            try:
                check_active()
                self._pace_request()
                check_active()
                timeout = self.timeout if deadline is None else min(self.timeout, deadline-time.perf_counter())
                if timeout <= 0:
                    raise VisionUnavailable("vision deadline exceeded") from TimeoutError()
                response = httpx.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=request_body,
                    timeout=timeout,
                    trust_env=self.trust_env,
                )
                if response.status_code >= 500 or response.status_code == 429:
                    last_provider_detail = response.text[:500]
                    rate_limited = response.status_code == 429 or "RESOURCE_EXHAUSTED" in response.text
                    raise httpx.HTTPStatusError(
                        f"Vision provider returned {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                response.raise_for_status()
                return response.json()
            except httpx.TimeoutException as error:
                last_error = error
            except httpx.HTTPStatusError as error:
                if error.response.status_code == 429 or error.response.status_code >= 500:
                    last_error = error
                else:
                    raise VisionUnavailable(
                        f"Vision provider error {error.response.status_code}: "
                        f"{error.response.text[:300]}"
                    ) from error
            except httpx.HTTPError as error:
                last_error = error
            if attempt < self.max_retries:
                from styleforge.common.backoff import delay as backoff_delay, retry_after
                delay = max(backoff_delay(attempt+1, base=15 if rate_limited else 1,
                                          cap=30 if rate_limited else 8, jitter=not rate_limited),
                            retry_after(last_error))
                if delay > 30 or (deadline is not None and time.perf_counter()+delay>=deadline):
                    raise VisionUnavailable("provider retry delay exceeds budget") from last_error
                if rate_limited and self.min_request_interval > 0:
                    with self._request_lock:
                        self._next_request_at = max(self._next_request_at, time.monotonic() + delay)
                else:
                    time.sleep(delay)
        raise VisionUnavailable(
            f"Vision provider unavailable after {self.max_retries + 1} attempts: "
            f"{type(last_error).__name__}: {last_error}"
            + (f"; provider_detail={last_provider_detail}" if last_provider_detail else "")
        ) from last_error

    @staticmethod
    def _extract_text(payload: dict[str, Any]) -> str:
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise VisionUnavailable(
                f"Vision provider returned an unexpected payload: {str(payload)[:300]}"
            ) from error
        if not isinstance(content, str):
            raise VisionUnavailable("Vision provider returned non-text content")
        return content


def vision_client_from_settings(settings: Settings) -> VisionClient | None:
    """Build the vision client, or None when the feature is disabled."""
    if not settings.vision_enabled:
        return None
    backup=getattr(settings,"vision_backup",None)
    if backup:
        from dataclasses import replace
        from styleforge.common.model_failover import ModelPair
        url,model,key=backup
        base=replace(settings,vision_backup=None,vision_max_retries=0)
        other=replace(base,vision_base_url=url,vision_model=model,vision_api_key=key)
        return ModelPair(vision_client_from_settings(base),vision_client_from_settings(other),"vision")
    return OpenAiVisionClient(
        base_url=settings.vision_base_url,
        model=settings.vision_model,
        api_key=settings.vision_api_key,
        timeout=settings.vision_timeout,
        max_retries=settings.vision_max_retries,
        max_tokens=settings.vision_max_tokens,
        thinking_budget=(settings.vision_thinking_budget
                         if settings.vision_model.lower().startswith("gemini") else None),
    )
