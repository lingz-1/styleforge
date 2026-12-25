"""Request-scoped admission control shared across concurrent workers."""

from contextvars import ContextVar
import json
from threading import Lock
from time import monotonic


class TurnBudget:
    def __init__(self, calls=24, tokens=160000, seconds=120):
        self.started = monotonic()
        self.deadline = self.started + seconds
        self.max_calls, self.max_tokens = calls, tokens
        self.calls = self.tokens = self.reserved = 0
        self.lock = Lock()

    def snapshot(self):
        with self.lock:
            return dict(
                calls=self.calls,
                tokens=self.tokens,
                max_calls=self.max_calls,
                max_tokens=self.max_tokens,
                elapsed_ms=int((monotonic() - self.started) * 1000),
            )

    def invoke(self, create, **options):
        # Reserve the UTF-8 size as a conservative input estimate until usage arrives.
        estimate = (
            len(
                json.dumps(
                    [options.get("messages"), options.get("tools")], ensure_ascii=False
                ).encode()
            )
            + 128
        )
        with self.lock:
            remaining = self.deadline - monotonic()
            available = self.max_tokens - self.tokens - self.reserved - estimate
            if self.calls >= self.max_calls or remaining <= 0 or available < 256:
                from styleforge.common.resilience import TurnExhausted
                raise TurnExhausted("Master turn budget exhausted")
            output = min(8192, available)
            self.reserved += estimate + output
            self.calls += 1
        spent = estimate + output
        try:
            options["timeout"] = min(options["timeout"], remaining)
            options["max_tokens"] = output
            response = create(**options)
            spent = getattr(getattr(response, "usage", None), "total_tokens", None) or spent
            return response
        finally:
            with self.lock:
                self.reserved -= estimate + output
                self.tokens += spent


budget = ContextVar("master_budget", default=None)


def completion(client, **kwargs):
    from styleforge.common.resilience import check_active
    check_active()
    pool = budget.get()
    create = client.chat.completions.create
    return pool.invoke(create, **kwargs) if pool else create(**kwargs)
