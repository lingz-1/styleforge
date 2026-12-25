"""Shared fault policy, bounded execution and process-local circuit breakers."""

from concurrent.futures import ThreadPoolExecutor, wait
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from threading import BoundedSemaphore, Lock, Event
from time import monotonic

import httpx
from styleforge.common.errors import StyleForgeError, ErrorCode


@dataclass(frozen=True)
class Fault:
    kind: str
    retryable: bool = False
    trip: bool = False


class OpenCircuit(TimeoutError):
    pass


class AgentTimeout(TimeoutError):
    pass


def classify(error):
    from styleforge.llm.client import LlmUnavailable, LlmInvalidJson, LlmSchemaViolation
    from styleforge.vision.vision_client import VisionUnavailable, VisionInvalidJson

    if isinstance(error, OpenCircuit):
        return Fault("circuit_open", True)
    if isinstance(error, StyleForgeError):
        return Fault(
            error.code.value.lower(),
            error.retryable,
            error.retryable
            and error.code
            in {
                ErrorCode.UPSTREAM_TIMEOUT,
                ErrorCode.LLM_UNAVAILABLE,
                ErrorCode.DEPENDENCY_UNAVAILABLE,
                ErrorCode.TOOL_TIMEOUT,
                ErrorCode.TOOL_UNAVAILABLE,
            },
        )
    if type(error).__name__ == "AgentBudgetExceeded":
        return Fault("budget")
    if isinstance(error, (LlmInvalidJson, LlmSchemaViolation, VisionInvalidJson)):
        return Fault("invalid_response", False, True)
    cause = error
    for _ in range(6):
        if isinstance(cause, OpenCircuit):
            return Fault("circuit_open", True)
        if isinstance(cause, TurnExhausted):
            return Fault("budget")
        status = getattr(cause, "status_code", None) or getattr(
            getattr(cause, "response", None), "status_code", None
        )
        if isinstance(status, int):
            if status in (401, 403):
                return Fault("access_denied")
            if status == 429:
                return Fault("rate_limit", True, True)
            if status in (408, 504):
                return Fault("timeout", True, True)
            if status >= 500:
                return Fault("upstream", True, True)
            return Fault("invalid_request")
        if (
            isinstance(cause, (TimeoutError, httpx.TimeoutException))
            or type(cause).__name__ == "APITimeoutError"
        ):
            return Fault("timeout", True, True)
        if (
            isinstance(cause, (ConnectionError, httpx.NetworkError))
            or type(cause).__name__ == "APIConnectionError"
        ):
            return Fault("network", True, True)
        if not cause.__cause__:
            break
        cause = cause.__cause__
    if isinstance(error, (LlmUnavailable, VisionUnavailable)):
        return Fault("unavailable", True, True)
    if isinstance(error, PermissionError):
        return Fault("access_denied")
    return Fault("validation" if isinstance(error, ValueError) else "internal")


class Circuit:
    def __init__(self, threshold=3, cooldown=30, clock=monotonic):
        self.lock = Lock()
        self.threshold = threshold
        self.cooldown = cooldown
        self.clock = clock
        self.failures = 0
        self.until = 0
        self.probing = False
        self.generation = 0

    def enter(self):
        with self.lock:
            if self.probing or self.until > self.clock():
                raise OpenCircuit("circuit open")
            self.probing = bool(self.until)
            return self.generation

    def finish(self, ticket, failed):
        with self.lock:
            if ticket != self.generation:
                return
            self.failures = self.failures + 1 if failed else 0
            if failed and (self.probing or self.failures >= self.threshold):
                self.until = self.clock() + self.cooldown
                self.generation += 1
            elif not failed:
                self.until = 0
            self.probing = False

    def call(self, fn):
        ticket = self.enter()
        failed = False
        try:
            return fn()
        except Exception as error:
            failed = classify(error).trip
            raise
        finally:
            self.finish(ticket, failed)


class Lane:
    """Release capacity only when the actual worker exits, even on timeout."""

    def __init__(self, size, name):
        self.slots = BoundedSemaphore(size)
        self.executor = ThreadPoolExecutor(max_workers=size, thread_name_prefix=name)

    def run(self, fn, seconds, stop=None):
        if seconds <= 0 or not self.slots.acquire(False):
            raise OpenCircuit("no worker capacity")
        try:
            future = self.executor.submit(copy_context().run, fn)
        except BaseException:
            self.slots.release()
            raise
        future.add_done_callback(lambda _: self.slots.release())
        done, _ = wait([future], timeout=seconds)
        if not done:
            if stop is not None:
                stop.set()
            future.cancel()
            raise AgentTimeout("agent deadline exceeded")
        return future.result()


AGENTS = Lane(16, "agent")
MODELS = Lane(24, "model")
PROVIDERS = Lane(32, "provider")
active: ContextVar = ContextVar("active_agent", default=None)


def check_active():
    guard = active.get()
    if guard is not None and guard.stop.is_set():
        raise AgentTimeout("expired agent")


class Guard:
    def __init__(self):
        self.stop = Event()
        self.breakers = None
        self.run_id = ""

    def run(self, fn, seconds):
        def worker():
            from styleforge.llm.client import llm_request_deadline

            token = active.set(self)
            try:
                with llm_request_deadline(seconds):
                    return fn()
            finally:
                active.reset(token)

        return AGENTS.run(worker, seconds, self.stop)


class Breakers:
    def __init__(self):
        self.lock = Lock()
        self.items = {}

    def get(self, key):
        with self.lock:
            if key not in self.items:
                self.items[key] = Circuit()
            return self.items[key]


def run_agent(workflow, key, fn, run_id=""):
    from styleforge.llm.turn_budget import budget

    pool = budget.get()
    seconds = getattr(workflow, "agent_time_budget_seconds", 45)
    if pool:
        seconds = min(seconds, pool.deadline - monotonic())
    if seconds <= 0:
        raise TurnExhausted("turn deadline exceeded")
    guard = Guard()
    guard.run_id = run_id
    breakers = getattr(workflow, "agent_breakers", None)
    guard.breakers = breakers
    circuit = breakers.get(key) if breakers is not None else Circuit()
    try:
        return circuit.call(lambda: guard.run(fn, seconds))
    except Exception as error:
        if guard.run_id:
            error.agent_started = True
            if guard.stop.is_set() and not run_id and hasattr(workflow, "_record_task_failure"):
                workflow._record_task_failure(run_id=guard.run_id, error=error, context_pack=None)
        raise


class TurnExhausted(TimeoutError):
    pass
