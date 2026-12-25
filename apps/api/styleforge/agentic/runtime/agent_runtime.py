"""AgentRuntime: one Agent model call through the whole Harness chain.

BEFORE every model call (frozen #15):
    ContextVisibilityPolicy → ContextAssembler → PromptAssembler → ContextGuard → LLM

AFTER it:
    parse the Agent's raw decision block → validate the frozen decision contract
    (``check_decision_contract``) → validate the control/tool combination → hand
    the single tool call (if any) to ToolRuntime.

Protocol errors (parse retry exhausted, contract violations, control/tool
mismatch, context limit) are reported back as ``AgentCallResult.protocol_error``;
the graph does the re-entry accounting (``protocol_error_count``, frozen #21).
The runtime never fabricates a control signal and never calls a tool the agent's
control is not allowed to.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from time import perf_counter
from contextlib import contextmanager
from contextvars import ContextVar
import logging
from typing import Any, Callable, Iterator, Type

from pydantic import BaseModel, ValidationError

from styleforge.common.task_events import progress

from styleforge.agentic.agentic_contract import (
    ExtensionDecision,
    ResearchDecision,
    StylistDecision,
    check_decision_contract,
)
from styleforge.agentic.context.assembler import ContextAssembler
from styleforge.agentic.context.grounding import required_searchable_kinds
from styleforge.agentic.context.guard import ContextGuard
from styleforge.agentic.context.prompt_assembler import PromptAssembler, PromptBundle
from styleforge.agentic.context.structured_context import StructuredContext, restore_tool_ids
from styleforge.agentic.context.rolling_compaction import (
    CONTEXT_COMPACTOR_AGENT,
    RollingContextCompactor,
)
from styleforge.agentic.context.visibility import ContextVisibilityPolicy
from styleforge.agentic.hooks.manager import HookManager
from styleforge.agentic.runtime.capability_registry import CapabilityRegistry
from styleforge.agentic.runtime.external_write_approval import ExternalWriteApprovalGateProtocol
from styleforge.agentic.runtime.tool_runtime import ToolRuntime
from styleforge.common.errors import ErrorCode

from styleforge.common.observability import observability
from styleforge.llm.client import (
    LlmUnavailable,
    ToolDefinition,
    ToolUseBlock,
    llm_request_deadline,
)

logger = logging.getLogger(__name__)

class ContextLimitError(RuntimeError):
    """The ContextGuard refused the model call (CONTEXT_LIMIT) — never faked."""


class AgentBudgetExceeded(LlmUnavailable):
    """A request-local Agent call or elapsed-time budget was exhausted."""


_ACTIVE_LLM_AGENT: ContextVar[str] = ContextVar("styleforge_active_llm_agent", default="unknown")


class _CountingLlm:
    """Transparent LLM wrapper that counts every model call.

    Critic / Evidence Synthesizer call ``runtime.llm.chat_json`` directly and
    tool-calling agents go through ``runtime.llm.chat_tools``; both are routed
    through this one seam so the harness can report a single ``llm_call_count``
    (the H2c front-end contract). Any other attribute transparently falls
    through to the wrapped client, so fakes keep recording ``calls`` verbatim.
    """

    def __init__(
        self,
        inner: Any,
        begin: Callable[[str, str], None],
        finish: Callable[[str, str, float, Any | None, Exception | None], None],
        timeout_for_call: Callable[[], float | None],
    ) -> None:
        self._inner = inner
        self._begin = begin
        self._finish = finish
        self._timeout_for_call = timeout_for_call

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def chat_tools(self, *args: Any, **kwargs: Any) -> Any:
        return self._observed("chat_tools", self._inner.chat_tools, *args, **kwargs)

    def chat_json(self, *args: Any, **kwargs: Any) -> Any:
        return self._observed("chat_json", self._inner.chat_json, *args, **kwargs)

    def _observed(
        self, operation: str, callback: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> Any:
        agent = _ACTIVE_LLM_AGENT.get()
        self._begin(operation, agent)
        started_at = perf_counter()
        try:
            from styleforge.common.resilience import MODELS, active, check_active
            check_active()
            seconds = self._timeout_for_call()
            guard = active.get()
            with llm_request_deadline(seconds):
                try:
                    def invoke():
                        if seconds is None:
                            return callback(*args, **kwargs)
                        return MODELS.run(lambda: callback(*args, **kwargs), seconds)

                    if guard and guard.breakers:
                        outcome = guard.breakers.get(("agent", agent)).call(invoke)
                    else:
                        outcome = invoke()
                except (TimeoutError, ConnectionError) as exc:
                    raise LlmUnavailable("model call unavailable") from exc
        except Exception as error:
            duration_ms = (perf_counter() - started_at) * 1000.0
            self._finish(operation, agent, duration_ms, None, error)
            from styleforge.common.resilience import classify
            retryable = classify(error).retryable
            observability.record_operation(
                "llm_call",
                success=False,
                duration_ms=duration_ms,
                retryable=retryable,
                error_code=ErrorCode.LLM_UNAVAILABLE.value,
                component="llm",
                method=operation,
                error_type=type(error).__name__,
            )
            raise
        diagnostics = outcome[-1] if isinstance(outcome, tuple) and outcome else None
        duration_ms = (perf_counter() - started_at) * 1000.0
        self._finish(operation, agent, duration_ms, diagnostics, None)
        observability.record_operation(
            "llm_call",
            success=True,
            duration_ms=duration_ms,
            retries=int(getattr(diagnostics, "retries", 0) or 0),
            degraded=bool(getattr(diagnostics, "degraded_reason", "")),
            component="llm",
            method=operation,
        )
        return outcome


@dataclass(frozen=True)
class AgentCallResult:
    """One validated agent turn: a decision, its tool calls, or an error.

    ``tool_uses`` carries the full batch a provider may emit in a single
    response (OpenAI-compatible parallel tool calls). ``tool_use`` stays as the
    first element for trace compatibility.
    """

    decision: BaseModel | None = None
    tool_uses: list[ToolUseBlock] = field(default_factory=list)
    tool_use: ToolUseBlock | None = None
    protocol_error: str | None = None
    missing_tool_call: bool = False
    error_code: str | None = None
    retryable: bool = False
    trace: dict[str, Any] = field(default_factory=dict)
    bundle: PromptBundle | None = None


# control → (min, max) native tool calls required (frozen decision contracts).
# ``max=None`` = unbounded: a provider may emit several parallel tool calls in
# one response, and Research/Stylist CONTINUE executes them all in order.
_TOOL_COUNT_RULES: dict[str, dict[str, tuple[int, int | None]]] = {
    "stylist": {"CONTINUE": (1, None), "CANDIDATE_READY": (0, 0), "NEED_USER": (0, 0)},
    "stylist_batch": {
        "CONTINUE": (1, None),
        "CANDIDATE_READY": (0, 0),
        "NEED_USER": (0, 0),
    },
    "research": {"CONTINUE": (1, None), "RESEARCH_COMPLETE": (0, 0), "NEED_USER": (0, 0)},
    "extension": {"CONTINUE": (1, None), "READY": (0, 0), "NEED_USER": (0, 0)},
}


def _expected_tool_count(agent: str, decision: BaseModel) -> tuple[int, int | None] | None:
    """The frozen control/tool contract per agent decision.

    ``None`` = no contract for this agent (no tool-count check).
    """
    return _TOOL_COUNT_RULES.get(agent, {}).get(getattr(decision, "control", None))


class AgentRuntime:
    def __init__(
        self,
        *,
        llm: Any,
        registry: CapabilityRegistry,
        instructions_root: Any,
        runtime_capabilities: frozenset[str] = frozenset(),
        approval_gate: ExternalWriteApprovalGateProtocol | None = None,
        hooks: HookManager | None = None,
        visibility: ContextVisibilityPolicy | None = None,
        guard: ContextGuard | None = None,
        context_compactor: RollingContextCompactor | None = None,
        state_projector: Any | None = None,
        agent_instruction_versions: dict[str, str] | None = None,
        memory_retriever: Any | None = None,
        max_model_calls: int | None = None,
        max_elapsed_seconds: float | None = None,
        max_single_model_call_seconds: float | None = None,
    ) -> None:
        # Every chat_tools / chat_json call (incl. Critic + Evidence Synthesizer,
        # which reach ``self.llm`` directly) bumps this counter.
        self.model_calls = 0
        self.provider_attempts = 0
        self.provider_retries = 0
        self.provider_diagnostics_complete = True
        self.llm_latency_ms = 0.0
        self.llm_latency_ms_by_agent: dict[str, float] = {}
        self.llm_call_timings: list[dict[str, Any]] = []
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.llm_calls_by_agent: dict[str, int] = {}
        self.llm_calls_by_method: dict[str, int] = {}
        self.tool_calls = 0
        self.successful_tool_calls = 0
        self.failed_tool_calls = 0
        self.tool_calls_by_name: dict[str, int] = {}
        self.tool_call_trace: list[dict[str, Any]] = []
        self.protocol_errors = 0
        self.retryable_protocol_errors = 0
        self.protocol_errors_by_agent: dict[str, int] = {}
        self.protocol_errors_by_code: dict[str, int] = {}
        self.protocol_error_examples: list[dict[str, Any]] = []
        self.context_compaction_attempts = 0
        self.context_compaction_used_llm = 0
        self.context_compaction_fallbacks = 0
        self.context_compaction_summary_calls = 0
        self.max_model_calls = (
            max(1, int(max_model_calls)) if max_model_calls is not None else None
        )
        self.max_elapsed_seconds = (
            max(0.1, float(max_elapsed_seconds))
            if max_elapsed_seconds is not None
            else None
        )
        self.max_single_model_call_seconds = (
            max(0.05, float(max_single_model_call_seconds))
            if max_single_model_call_seconds is not None
            else None
        )
        self.started_at = perf_counter()
        self.budget_exhausted_reason = ""
        self.llm = _CountingLlm(
            llm,
            self._begin_model_call,
            self._finish_model_call,
            self._model_call_timeout_seconds,
        )
        self.registry = registry
        self.runtime_capabilities = runtime_capabilities
        self.hooks = hooks
        self.visibility = visibility or ContextVisibilityPolicy()
        self.assembler = ContextAssembler(self.visibility, memory_retriever)
        self.prompt_assembler = PromptAssembler(
            instructions_root=instructions_root,
            agent_instruction_versions=agent_instruction_versions,
        )
        self.guard = guard or ContextGuard()
        self.structured_context = StructuredContext()
        self.context_compactor = context_compactor or RollingContextCompactor()
        # Opt-in SRCC group D. None preserves the existing recent-observations
        # prompt and rolling-compaction behavior.
        self.state_projector = state_projector
        self.tool_runtime = ToolRuntime(
            registry,
            hooks,
            runtime_capabilities=self.runtime_capabilities,
            approval_gate=approval_gate,
        )

    def _begin_model_call(self, method: str, agent: str) -> None:
        elapsed_seconds = perf_counter() - self.started_at
        if (
            self.max_elapsed_seconds is not None
            and elapsed_seconds >= self.max_elapsed_seconds
        ):
            self.budget_exhausted_reason = "elapsed_time"
            raise AgentBudgetExceeded(
                "Agent elapsed-time budget exhausted before the next model call"
            )
        if self.max_model_calls is not None and self.model_calls >= self.max_model_calls:
            self.budget_exhausted_reason = "model_calls"
            raise AgentBudgetExceeded(
                "Agent model-call budget exhausted before the next model call"
            )
        self.model_calls += 1
        self.llm_calls_by_agent[agent] = self.llm_calls_by_agent.get(agent, 0) + 1
        self.llm_calls_by_method[method] = self.llm_calls_by_method.get(method, 0) + 1

    def _finish_model_call(
        self,
        _method: str,
        _agent: str,
        duration_ms: float,
        diagnostics: Any | None,
        _error: Exception | None,
    ) -> None:
        if diagnostics is None and _error is not None:
            diagnostics = getattr(_error, "diagnostics", None)
        if diagnostics is None:
            self.provider_diagnostics_complete = False
        self.llm_latency_ms += duration_ms
        self.llm_latency_ms_by_agent[_agent] = self.llm_latency_ms_by_agent.get(_agent, 0.0) + duration_ms
        self.llm_call_timings.append({
            "agent": _agent, "method": _method, "duration_ms": round(duration_ms, 2),
            "status": "failed" if _error else "completed",
            "error_type": type(_error).__name__ if _error else "",
            "prompt_tokens": int(getattr(diagnostics, "prompt_tokens", 0) or 0) if diagnostics is not None else None,
            "completion_tokens": int(getattr(diagnostics, "completion_tokens", 0) or 0) if diagnostics is not None else None,
        })
        if diagnostics is None:
            # Missing provider telemetry is unknown, not an invented attempt.
            return
        retries = int(getattr(diagnostics, "retries", 0) or 0)
        self.provider_retries += retries
        self.provider_attempts += int(
            getattr(diagnostics, "provider_attempts", 1 + retries) or (1 + retries)
        )
        self.prompt_tokens += int(getattr(diagnostics, "prompt_tokens", 0) or 0)
        self.completion_tokens += int(
            getattr(diagnostics, "completion_tokens", 0) or 0
        )

    def _model_call_timeout_seconds(self) -> float | None:
        limits: list[float] = []
        if self.max_single_model_call_seconds is not None:
            limits.append(self.max_single_model_call_seconds)
        if self.max_elapsed_seconds is not None:
            limits.append(
                max(0.05, self.max_elapsed_seconds - (perf_counter() - self.started_at))
            )
        return min(limits) if limits else None

    def can_afford_calls(
        self,
        count: int,
        *,
        agents: tuple[str, ...] = (),
        call_scales: tuple[float, ...] = (),
    ) -> bool:
        """Reserve a complete optional operation, not just its first call.

        Recent wall-clock observations estimate time; the runtime's hard
        deadline still governs actual calls. Unseen agents use a conservative
        five-second estimate instead of assuming a free continuation. Optional
        per-call scales account for bounded sub-batches while retaining a 40%
        prompt/transport floor.
        """
        if self.max_model_calls is not None and self.model_calls + count > self.max_model_calls:
            return False
        if self.max_elapsed_seconds is None:
            return True
        remaining = self.max_elapsed_seconds - (perf_counter() - self.started_at)
        estimates = []
        for index in range(count):
            agent = agents[index] if index < len(agents) else None
            timings = [row["duration_ms"] / 1000 for row in self.llm_call_timings
                       if row.get("status") == "completed" and (agent is None or row.get("agent") == agent)]
            scale = call_scales[index] if index < len(call_scales) else 1.0
            estimates.append(max(timings[-3:], default=5.0) * max(0.4, scale))
        return remaining >= sum(estimates) * 1.2

    @contextmanager
    def llm_scope(self, agent: str) -> Iterator[None]:
        """Attribute direct structured-output calls to their owning agent."""
        token = _ACTIVE_LLM_AGENT.set(agent)
        try:
            yield
        finally:
            _ACTIVE_LLM_AGENT.reset(token)

    @property
    def llm_usage(self) -> dict[str, Any]:
        """Request-local foreground usage with logical/provider calls separated."""
        return {
            "logical_calls": self.model_calls,
            "provider_attempts": self.provider_attempts,
            "provider_retries": self.provider_retries,
            "provider_diagnostics_complete": self.provider_diagnostics_complete,
            "latency_ms": int(self.llm_latency_ms),
            "latency_ms_by_agent": {name: round(value, 2) for name, value in sorted(self.llm_latency_ms_by_agent.items())},
            "call_timings": list(self.llm_call_timings),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "by_agent": dict(sorted(self.llm_calls_by_agent.items())),
            "by_method": dict(sorted(self.llm_calls_by_method.items())),
            "budget": {
                "max_model_calls": self.max_model_calls,
                "max_elapsed_seconds": self.max_elapsed_seconds,
                "max_single_model_call_seconds": self.max_single_model_call_seconds,
                "exhausted": bool(self.budget_exhausted_reason),
                "exhausted_reason": self.budget_exhausted_reason,
            },
        }

    @property
    def tool_usage(self) -> dict[str, Any]:
        """Request-local native tool usage, separate from LLM provider calls."""
        return {
            "calls": self.tool_calls,
            "successful_calls": self.successful_tool_calls,
            "failed_calls": self.failed_tool_calls,
            "by_tool": dict(sorted(self.tool_calls_by_name.items())),
            "trace": [dict(row) for row in self.tool_call_trace],
        }

    @property
    def protocol_usage(self) -> dict[str, Any]:
        """Request-local Agent protocol failures, including recovered failures."""
        return {
            "errors": self.protocol_errors,
            "retryable_errors": self.retryable_protocol_errors,
            "by_agent": dict(sorted(self.protocol_errors_by_agent.items())),
            "by_code": dict(sorted(self.protocol_errors_by_code.items())),
            "examples": list(self.protocol_error_examples),
        }

    @property
    def compaction_usage(self) -> dict[str, Any]:
        """Request-local LLM context-compaction usage and fallbacks."""
        return {
            "attempts": self.context_compaction_attempts,
            "used_llm": self.context_compaction_used_llm,
            "fallbacks": self.context_compaction_fallbacks,
            "summary_calls": self.context_compaction_summary_calls,
        }

    @property
    def state_projection_usage(self) -> dict[str, Any]:
        """Request-local deterministic projection/recovery counters."""
        if self.state_projector is None:
            return {"enabled": False}
        return self.state_projector.usage()

    def _maybe_compact_context(
        self,
        agent: str,
        state: dict[str, Any],
        bundle: PromptBundle,
        guard: ContextGuard,
    ) -> PromptBundle:
        """Run the LLM rolling compactor only when the C layer is over budget.

        Reserving the summary calls *and* one foreground call keeps compaction
        from spending the budget the agent itself needs to answer. Any
        compactor fallback returns the original bundle so ``guard.check`` can
        apply its deterministic hard-budget safety net.
        """
        runtime_budget = guard.runtime_budget(bundle)
        if runtime_budget <= 0 or len(bundle.runtime_context) <= runtime_budget:
            return bundle
        if self.state_projector is not None:
            # SRCC first relies on deterministic state projection.  Only when
            # the projected prompt is still over budget AND a pre-call estimate
            # predicts a meaningful net character saving do we spend a model
            # call on a rolling summary.  If the estimate is unavailable or
            # negative, leave the hard safety net to ContextGuard.
            assess = getattr(self.context_compactor, "assess_summary_benefit", None)
            if not callable(assess):
                return bundle
            worth_it, _estimated_net, reason = assess(
                bundle,
                agent=agent,
                state=state,
                runtime_budget=runtime_budget,
            )
            if not worth_it:
                logger.debug(
                    "SRCC summary skipped agent=%s reason=%s",
                    agent,
                    reason,
                )
                return bundle
        summary_calls = self.context_compactor.max_summary_calls
        allow_model_call = self.can_afford_calls(
            summary_calls + 1,
            agents=(CONTEXT_COMPACTOR_AGENT,) * summary_calls + (agent,),
        )
        started_at = perf_counter()
        with self.llm_scope(CONTEXT_COMPACTOR_AGENT):
            outcome = self.context_compactor.compact_if_needed(
                bundle,
                agent=agent,
                state=state,
                llm=self.llm,
                runtime_budget=runtime_budget,
                allow_model_call=allow_model_call,
            )
        self.context_compaction_attempts += 1
        self.context_compaction_summary_calls += outcome.summary_calls
        if outcome.used_llm:
            self.context_compaction_used_llm += 1
        else:
            self.context_compaction_fallbacks += 1
        observability.record_operation(
            "context_compaction",
            success=True,
            degraded=not outcome.used_llm,
            duration_ms=(perf_counter() - started_at) * 1000.0,
            component="context_compactor",
            agent=agent,
            run_id=str(state.get("run_id") or ""),
            strategy="llm_rolling_summary" if outcome.used_llm else "guard_fallback",
            fallback_reason=outcome.fallback_reason,
            summary_calls=outcome.summary_calls,
            summarized_sections=len(outcome.summarized_sections),
            kept_recent_sections=len(outcome.kept_recent_sections),
            revision=outcome.revision,
            before_chars=outcome.before_chars,
            after_chars=outcome.after_chars,
        )
        return outcome.bundle

    # -- the one model call -------------------------------------------------

    def call(
        self,
        agent: str,
        state: dict[str, Any],
        *,
        decision_model: Type[BaseModel],
        allow_protocol_retry: bool = True,
    ) -> AgentCallResult:
        progress(agent)
        started_at = perf_counter()

        def observed(result: AgentCallResult) -> AgentCallResult:
            if result.protocol_error is not None:
                code = result.error_code or ErrorCode.AGENT_PROTOCOL_ERROR.value
                self.protocol_errors += 1
                if result.retryable:
                    self.retryable_protocol_errors += 1
                self.protocol_errors_by_agent[agent] = (
                    self.protocol_errors_by_agent.get(agent, 0) + 1
                )
                self.protocol_errors_by_code[code] = (
                    self.protocol_errors_by_code.get(code, 0) + 1
                )
                if len(self.protocol_error_examples) < 5:
                    self.protocol_error_examples.append(
                        {
                            "agent": agent,
                            "code": code,
                            "message": result.protocol_error[:500],
                            "retryable": result.retryable,
                        }
                    )
            observability.record_operation(
                "agent_call",
                success=result.protocol_error is None,
                duration_ms=(perf_counter() - started_at) * 1000.0,
                retryable=result.retryable,
                error_code=result.error_code or "",
                component="agent_runtime",
                agent=agent,
                run_id=str(state.get("run_id") or ""),
            )
            return result

        bundle = self.assemble_bundle(agent, state)
        if bundle.security_report.signal_count:
            observability.record_operation(
                "prompt_security",
                success=True,
                degraded=True,
                component="prompt_security",
                agent=agent,
                signal_count=bundle.security_report.signal_count,
            )
        bundle = self._maybe_compact_context(agent, state, bundle, self.guard)
        guard = self.guard.check(bundle)
        if guard.bundle is None:
            observability.record_operation(
                "agent_call",
                success=False,
                duration_ms=(perf_counter() - started_at) * 1000.0,
                error_code=ErrorCode.AGENT_EXECUTION_FAILED.value,
                component="context_guard",
                agent=agent,
                run_id=str(state.get("run_id") or ""),
            )
            raise ContextLimitError(f"context guard: {guard.status}: {'；'.join(guard.warnings)}")
        bundle = guard.bundle

        try:
            with self.llm_scope(agent):
                decision, tool_blocks, parse_error = self._request(
                    agent, bundle, decision_model, state
                )
            if parse_error is None:
                parse_error = _required_intent_error(decision, tool_blocks, state)
            if parse_error is not None and allow_protocol_retry:
                # One in-call parse retry (frozen #21: parse retry ≤ 1) with explicit
                # structured-output feedback — providers frequently slip into a
                # natural-language reply on the turn after a tool call. The hint
                # names the agent's exact decision shape so the retry is a template,
                # not an abstraction.
                with self.llm_scope(agent):
                    decision, tool_blocks, parse_error = self._request(
                        agent,
                        bundle,
                        decision_model,
                        state,
                        retry_hint=_retry_hint_for(agent, parse_error),
                    )
                if parse_error is None:
                    parse_error = _required_intent_error(decision, tool_blocks, state)
        except AgentBudgetExceeded as error:
            return observed(AgentCallResult(
                protocol_error=str(error),
                error_code=ErrorCode.AGENT_BUDGET_EXHAUSTED.value,
                retryable=False,
            ))
        except LlmUnavailable as error:
            from styleforge.common.resilience import classify
            # A transient provider failure (network blip, overload) is not a
            # logic error in the Agent: report it as a recoverable protocol
            # error so the graph re-enters (bounded by the frozen #21 protocol
            # budget) instead of crashing the whole run.
            return observed(
                AgentCallResult(
                    protocol_error="provider unavailable",
                    error_code=ErrorCode.LLM_UNAVAILABLE.value,
                    retryable=classify(error).retryable,
                )
            )
        if parse_error is not None:
            return observed(
                AgentCallResult(
                    protocol_error=_parse_error_observation(agent, parse_error),
                    error_code=ErrorCode.AGENT_PROTOCOL_ERROR.value,
                    retryable=True,
                )
            )

        violations = check_decision_contract(decision)
        if violations:
            return observed(
                AgentCallResult(
                    protocol_error="；".join(violations),
                    error_code=ErrorCode.AGENT_PROTOCOL_ERROR.value,
                    retryable=True,
                    decision=decision,
                )
            )

        allowed_tools = {tool.name for tool in bundle.tools}
        unauthorized_tools = sorted(
            {tool.name for tool in tool_blocks if tool.name not in allowed_tools}
        )
        if unauthorized_tools:
            return observed(
                AgentCallResult(
                    protocol_error=(
                        "本轮 Agent 无权调用这些工具：" + "、".join(unauthorized_tools)
                    ),
                    error_code=ErrorCode.TOOL_NOT_AUTHORIZED.value,
                    retryable=False,
                    decision=decision,
                )
            )

        expected = _expected_tool_count(agent, decision)
        if expected is not None:
            min_calls, max_calls = expected
            count = len(tool_blocks)
            if count < min_calls or (max_calls is not None and count > max_calls):
                if min_calls == max_calls:
                    label = f"{min_calls}"  # keep the historical "requires N tool call(s)" wording
                elif max_calls is None:
                    label = f"at least {min_calls}"
                else:
                    label = f"{min_calls}..{max_calls}"
                return observed(
                    AgentCallResult(
                        missing_tool_call=count == 0 and min_calls > 0,
                        protocol_error=_tool_count_observation(
                            agent,
                            getattr(decision, "control", None),
                            f"{label} tool call(s), got {count}",
                        ),
                        error_code=ErrorCode.AGENT_PROTOCOL_ERROR.value,
                        retryable=True,
                        decision=decision,
                    )
                )
        # H3a-5 (frozen gap 3): SEARCH_FIRST is a lifecycle contract, not a
        # prompt hint. Under a search_first grounding decision the research
        # agent must have *attempted* (good-faith checked) every missing kind a
        # deployed capability can resolve before it may RESEARCH_COMPLETE or
        # NEED_USER. Attempted ≠ resolved: a checked-but-empty search passes
        # (the synthesizer records the gap in uncertainties) — no dead loop.
        if agent == "research":
            grounding = state.get("grounding_context") or {}
            if grounding.get("decision") == "search_first":
                control = getattr(decision, "control", None)
                if control in ("RESEARCH_COMPLETE", "NEED_USER"):
                    required = required_searchable_kinds(
                        grounding.get("missing"), self.runtime_capabilities
                    )
                    attempted = set(state.get("grounding_attempted_kinds") or [])
                    if not required <= attempted:
                        return observed(
                            AgentCallResult(
                                protocol_error=(
                                    "Grounding requires verification first. Missing kinds "
                                    f"resolvable by your tools: {sorted(required)}; you have only "
                                    f"attempted {sorted(attempted)}. Use search_web/get_weather to "
                                    "check these before completing or asking the user."
                                ),
                                error_code=ErrorCode.AGENT_PROTOCOL_ERROR.value,
                                retryable=True,
                                decision=decision,
                            )
                        )
        tool_use = (
            tool_blocks[0] if len(tool_blocks) == 1 else (tool_blocks[0] if tool_blocks else None)
        )
        trace = {
            "agent": agent,
            "decision_summary": getattr(decision, "decision_summary", ""),
            "control": getattr(decision, "control", None),
            "prompt_profile_key": bundle.prompt_profile_key,
            "stable_prefix_fingerprint": bundle.stable_prefix_fingerprint,
        }
        return observed(
            AgentCallResult(
                decision=decision,
                tool_uses=list(tool_blocks),
                tool_use=tool_use,
                trace=trace,
                bundle=bundle,
            )
        )

    def assemble_bundle(
        self,
        agent: str,
        state: dict[str, Any],
        *,
        tools: list[ToolDefinition] | None = None,
        output_schema: dict[str, Any] | None = None,
    ) -> PromptBundle:
        """Assemble the prompt for one agent (frozen #15) — no guard applied."""
        context = self.assembler.assemble(agent, state)
        if tools is None:
            tools = self.registry.runtime_available(agent, self.runtime_capabilities)
        if self.state_projector is not None:
            context = self.state_projector.project(agent, state, context)
        if (self.structured_context.mode == "repair_only" and agent == "critic_batch"
                and set((output_schema or {}).get("properties", {})) == {"repairs"}
                and (state.get("batch_review_context") or {}).get("phase") == "directive_repair"):
            return self.prompt_assembler.build(
                agent, context, tools, output_schema=output_schema, directive_only=True,
            )
        is_review = agent == "critic_batch" and "reviews" in (output_schema or {}).get("properties", {})
        stable_review = is_review and self.structured_context.stable_review
        if is_review and (self.structured_context.mode == "review_named" or stable_review):
            bundle = self.prompt_assembler.build(
                agent, context, tools, output_schema=output_schema,
                named_reviews=self.structured_context.mode == "review_named", stable_review=stable_review,
            )
        else:
            bundle = self.prompt_assembler.build(agent, context, tools, output_schema=output_schema)
        if (self.structured_context.mode in {"review_positions", "review_structures"} and is_review
                and not tools and not bundle.security_report.signal_count
                and (context.batch_review_context or {}).get("phase") == "candidate_pool"
                and not (context.batch_review_context or {}).get("protocol_feedback")
                and (self.structured_context.mode != "review_structures" or "构型" not in bundle.model_user_message)):
            compact = self.prompt_assembler.build(
                agent, context, tools, output_schema=output_schema,
                review_positions=self.structured_context.mode == "review_positions",
                review_structures=self.structured_context.mode == "review_structures",
                stable_review=stable_review,
            )
            if (compact.security_report == bundle.security_report
                    and len(compact.model_user_message) < len(bundle.model_user_message)):
                return compact
        research = None
        if (self.structured_context.mode in {"apply", "shadow"} and agent == "research_synthesizer"
                and not tools and context.state_aware_observations):
            # Keep raw dependencies, errors, the state snapshot and protocol messages.
            raw = [item for item in context.tool_observations
                   if not (item.get("observation_ref") and "archived_chars" in item)]
            reduced = replace(context, tool_observations=raw, tool_free_projection=True)
            research = self.prompt_assembler.build(agent, reduced, tools, output_schema=output_schema)
        return self.structured_context.select(
            agent, context, bundle, getattr(self.guard, "char_budget", 0), research=research,
            state=state,
            rebuild=lambda projected: self.prompt_assembler.build(
                agent, projected, tools, output_schema=output_schema, stable_review=stable_review
            ),
        )

    def execute_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        state: dict[str, Any],
        agent: str,
        approval_id: str | None = None,
    ):
        """Execute through the runtime using the calling agent and its capability set.

        ``approval_id`` is a trusted host argument, never populated from model
        tool arguments or graph state.
        """
        started_at = perf_counter()
        from styleforge.common.resilience import check_active
        check_active()
        result = self.tool_runtime.execute(
            name,
            arguments,
            state=state,
            agent=agent,
            approval_id=approval_id,
        )
        self.tool_calls += 1
        self.tool_calls_by_name[name] = self.tool_calls_by_name.get(name, 0) + 1
        if result.status == "ok":
            self.successful_tool_calls += 1
        else:
            self.failed_tool_calls += 1
        self.tool_call_trace.append({
            "sequence": self.tool_calls,
            "tool": name,
            "argument_keys": sorted(str(key) for key in arguments),
            "status": str(result.status),
            "error_code": str(result.error_code or ""),
            "retryable": bool(result.retryable),
            "duration_ms": round((perf_counter() - started_at) * 1000.0, 2),
            "error_observation": (
                str(result.observation)[:500] if result.status != "ok" else ""
            ),
        })
        return result

    # -- internals ----------------------------------------------------------

    def _request(
        self,
        agent: str,
        bundle: PromptBundle,
        decision_model: Type[BaseModel],
        state: dict[str, Any],
        retry_hint: str | None = None,
    ) -> tuple[BaseModel | None, list[ToolUseBlock], str | None]:
        user_message = bundle.model_user_message
        if retry_hint:
            user_message = f"{user_message}\n\n{retry_hint}"
        # A Stylist that has not built anything yet, or is revising a rejected
        # draft, must act through a native tool. Asking the provider to require
        # a tool prevents the common valid-JSON-but-no-tool CONTINUE response
        # from burning a graph-level protocol retry. Terminal ready turns are
        # unaffected once a draft has been built.
        tool_choice = (
            "required"
            if agent in {"stylist", "stylist_batch"}
            and (not state.get("stylist_has_built") or bool(state.get("gate_feedback")))
            else "auto"
        )
        if agent == "research" and bundle.tools:
            grounding = state.get("grounding_context") or {}
            if grounding.get("decision") == "search_first":
                missing = required_searchable_kinds(
                    grounding.get("missing"), self.runtime_capabilities
                ) - set(state.get("grounding_attempted_kinds") or [])
                if missing:
                    tool_choice = "required"
                    user_message += "\n仍需实际查询：" + "、".join(sorted(missing))
        decision_text, tool_blocks, _ = self.llm.chat_tools(
            system=bundle.system_text,
            user=user_message,
            tools=bundle.tools,
            tool_choice=tool_choice,
        )
        if agent == "stylist_batch" and bundle.item_aliases:
            try:
                tool_blocks = restore_tool_ids(tool_blocks, bundle.item_aliases)
            except ValueError:
                return None, [], "单品编号无效，请仅使用本轮候选中的编号"
        decision, error = _parse_decision(decision_text, decision_model)
        if error is not None and decision is None and tool_blocks:
            # A tool-calling provider may return an empty assistant text when the
            # model decides to call a tool (the decision JSON is omitted), or a
            # prose prefix around the tools when its narration mode slips in —
            # both are the same signal: the call itself means "keep working".
            # The decision is synthesised as CONTINUE for the active agent and
            # the tool-count checks below still guard the call. A terminal
            # decision (RESEARCH_COMPLETE / CANDIDATE_READY) never carries tools,
            # so prose WITHOUT tools stays a protocol error — a completion is
            # never fabricated from narration.
            decision, tool_blocks, error = _infer_decision(
                agent, decision_model, tool_blocks, state
            )
        return decision, tool_blocks, error


def _retry_hint_for(agent: str, parse_error: str) -> str:
    """A parse-retry hint naming the exact decision shape for this agent.

    The generic "output a JSON object" hint is too abstract for a provider that
    just slipped into a natural-language reply; giving it the concrete template
    converts most of those into a valid decision block.
    """
    templates = {
        "research": '{"decision_summary": "...", "control": "CONTINUE" | "RESEARCH_COMPLETE"}',
        "stylist": '{"decision_summary": "...", "control": "CONTINUE" | "CANDIDATE_READY"}',
        "stylist_batch": '{"decision_summary": "...", "control": "CONTINUE"}',
        "extension": '{"decision_summary": "...", "control": "CONTINUE" | "READY"}',
    }
    example = templates.get(agent, '{"decision_summary": "..."}')
    return (
        f"你上一条输出无法解析为决策 JSON（{parse_error}）。"
        "你输出的是散文而不是决策块。"
        f"请只输出如下形式的 JSON 对象，不要任何其他文字：{example}"
    )


def _tool_count_observation(agent: str, control: str | None, expectation: str) -> str:
    """Re-entry observation for a control/tool-count mismatch.

    The raw English contract error (``stylist control CONTINUE requires at least
    1 tool call(s), got 0``) tells the model *what* failed but not *what to do* —
    a real provider repeatedly emits ``CONTINUE`` with a decision_summary that
    *describes* the plan instead of calling a tool, and the same observation gets
    replayed verbatim. This message forces the two-way choice (frozen #21:
    never fabricate a decision, never silently drop the turn):
    """
    if agent in {"stylist", "stylist_batch"}:
        return (
            f"你的控制信号 {control} 需要{expectation}，但你这次没有发出工具调用。"
            "你只有两个选择：\n"
            "1) CONTINUE → 必须伴随至少一个工具调用（modify_outfit / search_wardrobe / "
            "search_web / get_weather 等）；互不依赖的查询应并行发出；\n"
            "2) CANDIDATE_READY → 当前搭配已满足目标，直接提交（0 工具调用）。\n"
            "不要只描述你打算做什么——要么调用工具，要么提交当前方案。"
        )
    if agent == "research":
        return (
            f"你的控制信号 {control} 需要{expectation}，但你这次没有发出工具调用。"
            "CONTINUE 必须伴随至少一个工具调用，互不依赖的查询应并行发出；若外部事实已查够，请直接输出 "
            'control: "RESEARCH_COMPLETE"（0 工具调用）收尾。'
        )
    if agent == "extension":
        return (
            f"你的控制信号 {control} 需要{expectation}，但你这次没有发出工具调用。"
            "CONTINUE 必须伴随恰好一个工具调用（search_wardrobe / search_knowledge / "
            "search_web / inspect_outfit）；若确定性事实已足够，请直接输出 "
            'control: "READY"（0 工具调用）进入结果综合。'
        )
    return f"{agent} control {control} requires {expectation}"


def _parse_error_observation(agent: str, parse_error: str) -> str:
    """Re-entry observation for a parse/prose failure.

    The in-call retry already showed the exact schema template; this message is
    the last friendly instruction before the graph burns its protocol-error
    budget. It states the failure in plain Chinese (the raw pydantic error is
    English and mostly noise) and offers a graceful exit — a valid terminal
    decision — so a model stuck in narration mode can finish the turn instead of
    cycling prose forever.
    """
    exit_decision = {
        "research": '{"decision_summary": "...", "control": "RESEARCH_COMPLETE"}',
        "stylist": '{"decision_summary": "...", "control": "CANDIDATE_READY"}',
        "extension": '{"decision_summary": "...", "control": "READY"}',
    }.get(agent, '{"decision_summary": "..."}')
    return (
        f"你上一条输出无法解析为决策 JSON（{parse_error[:200]}）。"
        "你输出的是散文/叙述而不是决策块，散文会被程序丢弃。"
        "如果你需要查询或改动，就发起对应的工具调用（search_web / search_wardrobe / "
        "modify_outfit / get_weather / load_skill 等），正文只放决策 JSON；"
        "不要用自然语言描述你想做什么。"
        "请只输出一个 JSON 对象，不要任何其他文字。"
        "若你无法继续，直接输出这个合法决策来结束本回合："
        f"{exit_decision}"
    )


def _parse_decision(
    text: str, decision_model: Type[BaseModel]
) -> tuple[BaseModel | None, str | None]:
    cleaned = _strip_code_fence(text).strip()
    if not cleaned:
        return None, "empty decision block"
    try:
        decision = decision_model.model_validate_json(cleaned)
        return decision, None
    except (ValidationError, ValueError) as error:
        # A tool-calling provider may sandwich the decision JSON between natural
        # language ("I need to check… ```json {...} ```"). Extract the first
        # balanced JSON object before giving up (frozen #21 parse-retry budget).
        extracted = _extract_json_object(cleaned)
        if extracted is None:
            return None, str(error)[:500]
    try:
        decision = decision_model.model_validate_json(extracted)
    except (ValidationError, ValueError) as error:
        return None, str(error)[:500]
    return decision, None


def _required_intent_error(
    decision: BaseModel | None,
    tool_blocks: list[ToolUseBlock],
    state: dict[str, Any],
) -> str | None:
    """Require one LLM-owned semantic interpretation on workflow requests."""
    if not state.get("require_user_intent"):
        return None
    intent = getattr(decision, "intent", None) if decision is not None else None
    if intent is None:
        intent = state.get("user_intent")
    if intent is None:
        intent = next(
            (
                block.arguments.get("intent")
                for block in tool_blocks
                if isinstance(block.arguments.get("intent"), dict)
            ),
            None,
        )
    if intent is None:
        return "缺少必需的 intent：必须先用自然语言概括用户目标和要求。"
    goal_value = intent.get("goal") if isinstance(intent, dict) else getattr(intent, "goal", "")
    goal = str(goal_value or "").strip()
    if not goal:
        return "intent.goal 不能为空：必须概括用户希望得到的最终结果。"
    return None


def _extract_json_object(text: str) -> str | None:
    """Return the first balanced JSON object in ``text``, or None.

    Scans from the first ``{`` and tracks nesting while skipping quoted strings,
    so a leading prose prefix (or trailing explanation) around the JSON block is
    tolerated.
    """
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def _infer_decision(
    agent: str,
    decision_model: Type[BaseModel],
    tool_blocks: list[ToolUseBlock],
    state: dict[str, Any] | None = None,
) -> tuple[BaseModel | None, list[ToolUseBlock], str | None]:
    """Synthesise the decision a tool call implies when the assistant text is empty.

    Only reached when there was NO text at all AND at least one tool call — a
    legitimate OpenAI-compatible behaviour. The synthesised decision is minimal
    and the normal tool-count checks still apply.
    """
    if agent == "research" and decision_model is ResearchDecision:
        return ResearchDecision(decision_summary="", control="CONTINUE"), tool_blocks, None
    if agent in {"stylist", "stylist_batch"} and decision_model is StylistDecision:
        return StylistDecision(decision_summary="", control="CONTINUE"), tool_blocks, None
    if agent == "extension" and decision_model is ExtensionDecision:
        return ExtensionDecision(decision_summary="", control="CONTINUE"), tool_blocks, None
    return None, tool_blocks, "empty decision block with tool calls"


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines)
    return text
