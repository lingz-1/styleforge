"""Request-scoped progress. Never put prompts, tool arguments or drafts on the wire."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from contextvars import ContextVar
from contextlib import aclosing
from collections.abc import Callable
from functools import lru_cache

from starlette.concurrency import run_in_threadpool

from styleforge.common.errors import StyleForgeError

_sink: ContextVar[Callable[[str], None] | None] = ContextVar("task_progress", default=None)
_running: set[asyncio.Task] = set()
_PUBLIC_FIELDS = frozenset({
    "run_id", "user_id", "request", "task_type", "status", "result", "session_id",
    "message_id", "image_endpoint_template", "recovered_from_task_run", "llm_call_count",
})
_STAGES = {
    "route": "正在理解需求", "research": "正在核对外部信息",
    "stylist": "正在选择搭配", "stylist_batch": "正在组合多套候选",
    "critic": "正在审校搭配", "critic_batch": "正在审校多套候选",
    "extension": "正在分析衣橱", "save": "正在保存结果",
}


def public_response(payload: dict) -> dict:
    """Keep the final event and recovery endpoint on the same public contract."""
    return {key: value for key, value in payload.items() if key in _PUBLIC_FIELDS}


def public_recovery(payload: dict) -> dict:
    result = public_response(payload)
    for key in ("idempotency_key", "error_message"):
        if key in payload:
            result[key] = payload[key]
    if isinstance(payload.get("response"), dict):
        result["response"] = public_response(payload["response"])
    return result


def progress(stage: str) -> None:
    sink = _sink.get()
    if sink and stage in _STAGES:
        sink(stage)


@lru_cache(maxsize=1)
def _tokenizer(path):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(path)
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer


def answer_pieces(message: str) -> list[str]:
    """Use source offsets, never decoded tokens: preserve spaces, emoji and exact approved text."""
    path = os.getenv("STYLEFORGE_CONTEXT_TOKENIZER")
    if path:
        try:
            offsets = _tokenizer(path).encode(message, add_special_tokens=False).offsets
            ends = sorted({0, len(message), *(end for _, end in offsets if 0 < end < len(message))})
            return [message[start:end] for start, end in zip(ends, ends[1:])]
        except Exception:
            logging.getLogger(__name__).warning("local tokenizer unavailable, using text segments")
    return re.findall(r"[a-zA-Z0-9_]+|.", message, re.DOTALL)


async def approved_deltas(message, provider):
    offset = 0
    if provider and message:
        try:
            async with aclosing(provider(message)) as chunks:
                async for chunk in chunks:
                    if not isinstance(chunk, str) or not message.startswith(chunk, offset):
                        break
                    if chunk:
                        offset += len(chunk)
                        yield chunk
                    if offset == len(message):
                        return
        except Exception:
            logging.getLogger(__name__).warning("Public stream interrupted, resuming saved text")
    if offset < len(message):
        for piece in await run_in_threadpool(answer_pieces, message[offset:]):
            yield piece


async def stream_task(execute, payload, provider=None):
    """Run once even if the browser detaches. Recovery reads the persisted response."""
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()
    active = True
    sequence = 0
    fresh = False

    def event(kind, data):
        nonlocal sequence
        sequence += 1
        return f"id: {sequence}\nevent: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    def report(stage):
        nonlocal fresh
        if stage == "save":
            fresh = True
        if active:
            loop.call_soon_threadsafe(queue.put_nowait, ("stage", _STAGES[stage]))

    async def worker():
        token = _sink.set(report)
        try:
            result = await run_in_threadpool(execute, payload)
            queue.put_nowait(("result", public_response(result)))
        except StyleForgeError as exc:
            queue.put_nowait(("error", dict(status=exc.status_code, message=exc.message,
                                            code=exc.code.value, retryable=exc.retryable)))
        except Exception:
            logging.getLogger(__name__).exception("task stream failed")
            queue.put_nowait(("error", dict(status=500, message="任务执行失败，请使用请求编号排查")))
        finally:
            _sink.reset(token)

    task = asyncio.create_task(worker())
    _running.add(task)
    task.add_done_callback(_running.discard)
    try:
        yield event("stage", "已接收请求")
        while True:
            try:
                kind, data = await asyncio.wait_for(queue.get(), timeout=10)
            except asyncio.TimeoutError:
                yield ": keep-alive\n\n"
                continue
            if kind == "result":
                # Structured agent calls are private. Stream only the saved, redacted answer.
                answer = data.get("result")
                if isinstance(answer, dict):
                    message = answer.get("message") or answer.get("summary")
                    if isinstance(message, str):
                        async for piece in approved_deltas(message, provider if fresh else None):
                            yield event("delta", piece)
            yield event(kind, data)
            if kind != "stage":
                return
    finally:
        active = False
