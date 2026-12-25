"""Switch only to explicitly configured providers. Never replay a partial stream."""

import logging
from dataclasses import replace
from functools import lru_cache
from time import perf_counter

from styleforge.common.resilience import Circuit, PROVIDERS, OpenCircuit, classify, check_active

log = logging.getLogger(__name__)


@lru_cache(maxsize=128)
def provider_breaker(kind, url, model):
    return Circuit()


class ModelPair:
    def __init__(self, primary, backup, kind):
        self.primary = primary
        self.backup = backup
        self.kind = kind

    def __getattr__(self, name):
        return getattr(self.primary, name)

    def circuit(self, provider):
        return provider_breaker(self.kind, provider.base_url, provider.model)

    def _call(self, method, *args, **kwargs):
        from styleforge.llm.client import (
            LlmCallDiagnostics,
            LlmUnavailable,
            _REQUEST_DEADLINE,
            llm_request_deadline,
        )
        from styleforge.vision.vision_client import VisionUnavailable

        unavailable = VisionUnavailable if self.kind == "vision" else LlmUnavailable
        started = perf_counter()
        end = min(_REQUEST_DEADLINE.get() or float("inf"), started + self.primary.timeout)
        attempts = 0
        for provider in (self.primary, self.backup):
            check_active()
            remaining = end - perf_counter()
            if remaining <= 0:
                raise unavailable("model deadline exhausted") from TimeoutError()
            seconds = remaining / 2 if provider is self.primary else remaining

            def invoke(target=provider, limit=seconds):
                with llm_request_deadline(limit):
                    return getattr(target, method)(*args, **kwargs)

            try:
                result = self.circuit(provider).call(lambda: PROVIDERS.run(invoke, seconds))
            except Exception as error:
                fault = classify(error)
                if provider is self.primary and (fault.trip or isinstance(error, OpenCircuit)):
                    attempts = 0 if isinstance(error, OpenCircuit) else 1
                    log.warning("model_failover kind=%s fault=%s", self.kind, fault.kind)
                    continue
                if isinstance(error, (TimeoutError, ConnectionError)):
                    raise unavailable("model temporary failure") from error
                raise
            if provider is self.backup:
                if isinstance(result, tuple) and isinstance(result[-1], LlmCallDiagnostics):
                    info = result[-1]
                    result = (
                        *result[:-1],
                        replace(
                            info,
                            degraded_reason="backup_model",
                            provider_attempts=info.provider_attempts + attempts,
                            latency_ms=int((perf_counter() - started) * 1000),
                        ),
                    )
                if isinstance(result, dict):
                    result = {**result, "_served_by": provider.model}
            return result

    def chat_json(self, *a, **kw):
        return self._call("chat_json", *a, **kw)

    def chat_tools(self, *a, **kw):
        return self._call("chat_tools", *a, **kw)

    def analyze_image(self, *a, **kw):
        return self._call("analyze_image", *a, **kw)

    def analyze_images(self, *a, **kw):
        return self._call("analyze_images", *a, **kw)

    async def stream_approved(self, message):
        emitted = False
        for provider in (self.primary, self.backup):
            breaker = self.circuit(provider)
            ticket = None
            failed = False
            try:
                ticket = breaker.enter()
                async for piece in provider.stream_approved(message):
                    emitted = True
                    yield piece
                return
            except Exception as error:
                failed = classify(error).trip
                if (
                    emitted
                    or provider is self.backup
                    or not (failed or isinstance(error, OpenCircuit))
                ):
                    raise
            finally:
                if ticket is not None:
                    breaker.finish(ticket, failed)
