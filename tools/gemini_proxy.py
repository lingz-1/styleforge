# OpenAI-compatible proxy -> Gemini (Vertex AI via google-genai SDK).
#
# wardrowbe calls a plain OpenAI /chat/completions endpoint. The AQ API key only
# works on Vertex AI (Agent Platform), whose native OpenAI-compatible endpoint
# requires an OAuth token - not something wardrowbe can provide. So this small
# FastAPI app translates OpenAI-format requests into google-genai Vertex calls.
#
# Usage:
#   "D:/anaconda/envs/cc-python/python.exe" gemini_proxy.py
#   -> listens on 0.0.0.0:5088
# Then point wardrowbe's AI_BASE_URL at http://host.docker.internal:5088/v1

import base64
import io
import json
import os
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from dotenv import load_dotenv
from google import genai
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
PROJECT_ID = os.environ.get("MY_PROJECT_ID", "").strip()
LOCATION = os.environ.get("GCP_LOCATION", "us-central1").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
try:
    UPSTREAM_TIMEOUT_MS = max(
        5_000,
        int(os.environ.get("GEMINI_PROXY_UPSTREAM_TIMEOUT_MS", "55000")),
    )
except ValueError:
    UPSTREAM_TIMEOUT_MS = 55_000

if not GEMINI_API_KEY or not PROJECT_ID:
    sys.exit("Error: GEMINI_API_KEY and MY_PROJECT_ID must be set in .env")

client = genai.Client(
    vertexai=True,
    project=PROJECT_ID,
    location=LOCATION,
    api_key=GEMINI_API_KEY,
    http_options={
        "timeout": UPSTREAM_TIMEOUT_MS,
        # StyleForge owns the visible retry budget. Disabling the SDK's
        # five-attempt exponential backoff prevents one 429 from blocking a
        # user request for several minutes.
        "retry_options": {"attempts": 1},
    },
)

print(f"Gemini proxy ready -> {GEMINI_MODEL} @ vertex:{PROJECT_ID} ({LOCATION})")


def _image_from_url(image_url: str) -> Image.Image:
    """image_url may be a base64 data URI or an http(s) URL."""
    if image_url.startswith("data:"):
        # data:image/jpeg;base64,XXXX
        header, _, b64 = image_url.partition(",")
        raw = base64.b64decode(b64)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    if image_url.startswith("http://") or image_url.startswith("https://"):
        import urllib.request
        req = urllib.request.Request(image_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
        return Image.open(io.BytesIO(raw)).convert("RGB")
    raise ValueError("image_url must be a base64 data URI or an http(s) URL")


def _convert_openai_messages(messages: list[dict]) -> tuple[list[str], list[Image.Image]]:
    """Split OpenAI chat messages into text list + PIL images."""
    text_parts: list[str] = []
    images: list[Image.Image] = []

    for msg in messages:
        content = msg.get("content")

        if isinstance(content, str):
            text_parts.append(content)
            continue

        if isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    text_parts.append(part)
                    continue
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "text":
                    text_parts.append(part.get("text", ""))
                elif ptype == "image_url":
                    iu = part.get("image_url")
                    url = iu if isinstance(iu, str) else (iu or {}).get("url", "")
                    if url:
                        images.append(_image_from_url(url))

    return text_parts, images


def _generation_metadata(response) -> tuple[str, dict]:
    """Expose upstream truncation and real usage instead of invented counts."""
    candidates = getattr(response, "candidates", None) or []
    reason = getattr(candidates[0], "finish_reason", None) if candidates else None
    reason = getattr(reason, "value", reason)
    finish = "length" if reason == "MAX_TOKENS" else "stop" if reason == "STOP" else "content_filter"
    metadata = getattr(response, "usage_metadata", None)
    if metadata is None:
        return finish, {}
    prompt = getattr(metadata, "prompt_token_count", None)
    visible = getattr(metadata, "candidates_token_count", None)
    thoughts = getattr(metadata, "thoughts_token_count", None) or 0
    total = getattr(metadata, "total_token_count", None)
    usage = {}
    if prompt is not None:
        usage["prompt_tokens"] = prompt
    if visible is not None:
        usage["completion_tokens"] = visible + thoughts
        usage["completion_tokens_details"] = {"reasoning_tokens": thoughts}
    if total is not None:
        usage["total_tokens"] = total
    return finish, usage


def _chat_completions(body: dict) -> dict:
    messages = body.get("messages", [])
    max_tokens = body.get("max_tokens", 1024)
    temperature = body.get("temperature", 0.2)
    thinking_budget = body.get("thinking_budget")

    text_parts, images = _convert_openai_messages(messages)

    contents = text_parts + images
    if not contents:
        raise ValueError("Empty request: no text or images provided")

    generation_config = {
        "max_output_tokens": max_tokens,
        "temperature": temperature,
    }
    if isinstance(thinking_budget, int) and thinking_budget >= 0:
        generation_config["thinking_config"] = {
            "thinking_budget": thinking_budget,
        }

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config=generation_config,
    )

    text = response.text or ""

    finish_reason, usage = _generation_metadata(response)

    return {
        "id": "chatcmpl-geminiproxy",
        "object": "chat.completion",
        "created": 0,
        "model": GEMINI_MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage,
    }


def _list_models() -> dict:
    return {
        "object": "list",
        "data": [
            {
                "id": GEMINI_MODEL,
                "object": "model",
                "owned_by": "google",
            }
        ],
    }


# --- HTTP server (stdlib only, no Flask/FastAPI needed) ---
# ThreadingHTTPServer lets the batch-recognition backend run concurrent calls.


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, payload: dict, raw: bytes | None = None) -> None:
        body = raw if raw is not None else json.dumps(payload).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            # The caller may have enforced a shorter deadline than Vertex.
            # A disconnected response is already terminal; do not try to send
            # a second error response on the same closed socket.
            return

    def _read_body(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw or b"{}")

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self._send(404, {"error": {"message": f"not found: {self.path}"}})
            return
        try:
            body = self._read_body()
            result = _chat_completions(body)
            self._send(200, result)
        except Exception as e:
            import traceback
            traceback.print_exc()
            # Preserve upstream 429/auth status instead of hiding all errors as 500.
            code = getattr(e, "code", 500)
            status = code if isinstance(code, int) and 400 <= code <= 599 else 500
            self._send(status, {"error": {"message": str(e)}})

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/v1/models":
            self._send(200, _list_models())
        else:
            self._send(404, {"error": {"message": f"not found: {self.path}"}})

    def log_message(self, fmt, *args):
        print(f"[proxy] {self.client_address[0]} {fmt % args}", flush=True)


if __name__ == "__main__":
    host = os.environ.get("PROXY_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = int(os.environ.get("PROXY_PORT", "5088"))
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    print(f"Gemini OpenAI-proxy listening on http://{host}:{port}/v1")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
