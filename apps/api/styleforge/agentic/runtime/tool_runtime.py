"""ToolRuntime: execute a tool call through the harness gate chain (frozen §7).

Chain: access policy + schema validate + egress prepare → PreToolUse hook →
precondition (Layer 3) → handler → untrusted-result boundary for remote reads →
PostToolUse / OnToolError → normalized ToolCallResult.

The runtime centralizes tool invocation (pydantic
``model_validate`` → handler) into the full harness chain. It never makes
business decisions: whether a tool call is *legal* for the current agent turn
(0 vs 1 call, which control signal) is the AgentRuntime's decision contract;
whether a tool may run *right now* given execution state is the registry's
Layer-3 precondition, surfaced here as ``PRECONDITION_FAILED``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import logging
from time import perf_counter
from typing import Any

from pydantic import ValidationError

from styleforge.agentic.hooks.manager import HookManager, ON_TOOL_ERROR, POST_TOOL_USE, PRE_TOOL_USE
from styleforge.agentic.runtime.capability_registry import CapabilityRegistry, ToolAccess
from styleforge.agentic.runtime.external_write_approval import (
    ExternalWriteApprovalError,
    ExternalWriteApprovalGateProtocol,
    audit_actor,
)
from styleforge.agentic.context.prompt_security import (
    prepare_outbound_tool_arguments,
    wrap_untrusted_tool_observation,
)
from styleforge.common.errors import ErrorCode
from styleforge.common.observability import observability
from styleforge.security.egress import authorized_read, has_tool_grant


logger = logging.getLogger(__name__)

# ToolCallResult.status values — a fact the Agent observes, never a crash.
STATUS_OK = "ok"
STATUS_PRECONDITION_FAILED = "precondition_failed"
STATUS_APPROVAL_REQUIRED = "approval_required"
STATUS_ERROR = "error"


class ToolContext:
    """Execution-time view of the Execution State for stateful handlers.

    Handlers *read* state through ``get`` and return write-backs through
    ``ToolCallResult.state_updates``; they never mutate ``self._state``
    directly. There is exactly one place that persists changes — the graph
    node that calls ToolRuntime — so there is no second state source
    (frozen #2). Runtime dependencies (connection, providers) stay captured
    in the handler closure, never in the serializable state.
    """

    __slots__ = ("_state", "agent")

    def __init__(self, state: dict[str, Any], *, agent: str | None = None) -> None:
        self._state = state
        # Trusted runtime identity, never a model-supplied tool argument.
        self.agent = agent

    def get(self, key: str, default: Any = None) -> Any:
        return self._state.get(key, default)


@dataclass
class ToolCallResult:
    """Normalized outcome of one tool execution, returned to the Agent."""

    observation: str
    state_updates: dict[str, Any] = field(default_factory=dict)
    status: str = STATUS_OK
    error_code: str | None = None
    retryable: bool = False


class ToolRuntime:
    def __init__(
        self,
        registry: CapabilityRegistry,
        hooks: HookManager | None = None,
        *,
        runtime_capabilities: frozenset[str] = frozenset(),
        approval_gate: ExternalWriteApprovalGateProtocol | None = None,
    ) -> None:
        self.registry = registry
        self.hooks = hooks or HookManager()
        self.runtime_capabilities = frozenset(runtime_capabilities)
        self.approval_gate = approval_gate

    def check_precondition(self, name: str, state: dict[str, Any]) -> str | None:
        """Layer 3: ``None`` means runnable, a string is the failure reason."""
        return self.registry.check_precondition(name, state)

    def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        state: dict[str, Any],
        agent: str | None = None,
        approval_id: str | None = None,
    ) -> ToolCallResult:
        """Run one tool call and normalize the result for the Agent loop."""
        started_at = perf_counter()

        def observed(result: ToolCallResult) -> ToolCallResult:
            if result.status != STATUS_OK:
                run = str(state.get("run_id") or "")
                resource = hashlib.sha256(run.encode()).hexdigest()
                decision = "pending" if result.status == STATUS_APPROVAL_REQUIRED else "denied"
                if result.error_code in {ErrorCode.TOOL_TIMEOUT.value, ErrorCode.TOOL_EXECUTION_FAILED.value,
                                         ErrorCode.TOOL_UNAVAILABLE.value}:
                    decision = "failed"
                logger.info(
                    "security.tool_outcome tool=%s status=%s code=%s actor=%s resource=run:%s decision=%s",
                    name if self.registry.contains(name) else "unknown",
                    result.status, result.error_code or "unspecified",
                    json.dumps(audit_actor()), resource, decision,
                )
            observability.record_operation(
                "tool_call",
                success=result.status == STATUS_OK,
                duration_ms=(perf_counter() - started_at) * 1000.0,
                retryable=result.retryable,
                error_code=result.error_code or "",
                component="tool_runtime",
                tool=name if self.registry.contains(name) else "unknown",
                run_id=str(state.get("run_id") or ""),
            )
            return result

        if not self.registry.contains(name):
            return observed(
                self._fail(
                    "unknown",
                    STATUS_ERROR,
                    "未注册的工具",
                    error_code=ErrorCode.TOOL_NOT_FOUND,
                )
            )

        capability = self.registry.capability(name)
        access_denial = self._access_denial(capability, agent)
        if access_denial is not None:
            return observed(
                self._fail(
                    name,
                    STATUS_ERROR,
                    f"工具调用未被授权：{name}（{access_denial}）",
                    error_code=ErrorCode.TOOL_NOT_AUTHORIZED,
                )
            )

        try:
            validated = capability.input_model.model_validate(arguments)
        except ValidationError:
            return observed(
                self._fail(
                    name,
                    STATUS_ERROR,
                    f"工具参数不合法（{name}）",
                    error_code=ErrorCode.TOOL_INPUT_INVALID,
                )
            )

        if capability.access is ToolAccess.EXTERNAL_WRITE:
            undeclared = (
                set(arguments) - set(capability.egress_fields)
                if isinstance(arguments, dict)
                else set()
            )
            if undeclared:
                return observed(
                    self._fail(
                        name,
                        STATUS_ERROR,
                        f"外部写入参数包含未授权字段（{name}）",
                        error_code=ErrorCode.TOOL_INPUT_INVALID,
                    )
                )
            authorization = self._authorize_external_write(
                capability, validated, state=state, approval_id=approval_id
            )
            if authorization is not None:
                return observed(authorization)

        prepared = validated
        if capability.access is ToolAccess.EXTERNAL_READ:
            prepared, outbound_violation = prepare_outbound_tool_arguments(
                name, validated, fields=capability.egress_fields
            )
            if outbound_violation is not None:
                return observed(
                    self._fail(
                        name,
                        STATUS_ERROR,
                        "外部工具调用已被 Prompt Security 策略阻止",
                        error_code=ErrorCode.PROMPT_INJECTION_BLOCKED,
                    )
                )

            if not authorized_read(name, prepared.model_dump(mode="json")):
                return observed(
                    self._fail(
                        name, STATUS_ERROR, "外部工具缺少用户或数据来源授权",
                        error_code=ErrorCode.TOOL_NOT_AUTHORIZED,
                    )
                )

        # Hooks only receive arguments after schema and prompt-security checks;
        # rejected external payloads must not escape through telemetry hooks.
        self.hooks.trigger(PRE_TOOL_USE, {"tool": name, "arguments": prepared.model_dump()})

        # Layer 3 — temporary execution conditions (never schema removal).
        precondition = self.registry.check_precondition(name, state)
        if precondition is not None:
            result = ToolCallResult(
                observation=precondition,
                status=STATUS_PRECONDITION_FAILED,
                error_code=ErrorCode.TOOL_PRECONDITION_FAILED.value,
            )
            self.hooks.trigger(
                POST_TOOL_USE,
                {
                    "tool": name,
                    "observation": precondition,
                    "status": STATUS_PRECONDITION_FAILED,
                    "error_code": result.error_code,
                    "retryable": False,
                },
            )
            return observed(result)

        try:
            outcome = capability.handler(prepared, ToolContext(state, agent=agent))
        except Exception as error:  # noqa: BLE001 — normalize every failure into a fact
            if isinstance(error, TimeoutError):
                code = ErrorCode.TOOL_TIMEOUT
                retryable = True
            elif isinstance(error, ConnectionError):
                code = ErrorCode.TOOL_UNAVAILABLE
                retryable = True
            else:
                code = ErrorCode.TOOL_EXECUTION_FAILED
                retryable = False
            logger.warning(
                "tool_execution_failed tool=%s code=%s error_type=%s",
                name,
                code.value,
                type(error).__name__,
            )
            failure_observation = (
                f"工具执行失败（{name}）：{type(error).__name__}"
            )
            if capability.access in {ToolAccess.EXTERNAL_READ, ToolAccess.EXTERNAL_WRITE}:
                failure_observation = wrap_untrusted_tool_observation(name, failure_observation)
            failure = self._fail(
                name,
                STATUS_ERROR,
                failure_observation,
                error_code=code,
                retryable=retryable,
            )
            return observed(failure)

        if not isinstance(outcome, ToolCallResult):
            outcome = ToolCallResult(observation=str(outcome))
        outcome = self._protect_remote_outcome(capability.access, name, outcome)
        self.hooks.trigger(
            POST_TOOL_USE,
            {
                "tool": name,
                "observation": outcome.observation,
                "status": outcome.status,
                "state_updates": outcome.state_updates,
                "error_code": outcome.error_code,
                "retryable": outcome.retryable,
            },
        )
        return observed(outcome)

    def _access_denial(self, capability: Any, agent: str | None) -> str | None:
        access = capability.access
        if not isinstance(access, ToolAccess):
            return "访问能力必须由 ToolAccess 显式声明"
        if access is ToolAccess.UNCLASSIFIED:
            return "工具未声明访问能力"
        if access is ToolAccess.EXTERNAL_WRITE:
            if not capability.egress_fields:
                return "外部写入未声明允许外发的字段"
            schema_fields = set(capability.input_model.model_fields)
            unknown = set(capability.egress_fields) - schema_fields
            if unknown:
                return "外发字段与工具输入契约不一致"
            if set(capability.egress_fields) != schema_fields:
                return "外部写入必须显式声明全部输入字段"
            if self.approval_gate is None:
                return "外部写入未接入人工确认通道，默认禁止"
        if access is ToolAccess.EXTERNAL_READ:
            if not capability.egress_fields:
                return "外部读取未声明允许外发的字段"
            unknown = set(capability.egress_fields) ^ set(capability.input_model.model_fields)
            if unknown:
                return "外发字段与工具输入契约不一致"
        missing_dependencies = set(capability.requires) - self.runtime_capabilities
        if missing_dependencies:
            return "工具依赖能力未部署"
        if capability.agents and agent not in capability.agents:
            return "当前 Agent 无权使用该工具"
        return None

    def _authorize_external_write(
        self,
        capability: Any,
        validated: Any,
        *,
        state: dict[str, Any],
        approval_id: str | None,
    ) -> ToolCallResult | None:
        """Require a host-issued, single-use confirmation bound to these bytes."""
        gate = self.approval_gate
        if gate is None:
            return self._fail(
                capability.name,
                STATUS_ERROR,
                f"工具调用未被授权：{capability.name}（外部写入未接入人工确认通道）",
                error_code=ErrorCode.TOOL_NOT_AUTHORIZED,
            )
        payload = validated.model_dump(mode="json")
        run_id = str(state.get("run_id") or "")
        if approval_id is None:
            try:
                pending = gate.request(
                    run_id=run_id,
                    tool_name=capability.name,
                    arguments=payload,
                )
            except ExternalWriteApprovalError as error:
                return self._fail(
                    capability.name,
                    STATUS_ERROR,
                    f"工具调用未执行：{error}",
                    error_code=ErrorCode.TOOL_NOT_AUTHORIZED,
                )
            return ToolCallResult(
                observation=(
                    "外部写入需要用户确认，尚未执行。"
                    f"确认编号：{pending.approval_id}。"
                    "请由应用层展示待确认内容，只有受信宿主确认后才可重新提交写入。"
                ),
                status=STATUS_APPROVAL_REQUIRED,
                error_code=ErrorCode.TOOL_APPROVAL_REQUIRED.value,
                retryable=False,
            )
        try:
            if not has_tool_grant(capability.name, f"run:{run_id}"):
                # Deny before consuming a valid approval, including custom gates.
                record = getattr(gate, "record_grant_denial", None)
                if record is not None:
                    record(
                        str(approval_id), run_id=run_id, tool_name=capability.name,
                        arguments=payload,
                    )
                return self._fail(
                    capability.name, STATUS_ERROR, "缺少用户对本次写入的独立授权",
                    error_code=ErrorCode.TOOL_NOT_AUTHORIZED,
                )
            denial = gate.consume(
                str(approval_id),
                run_id=run_id,
                tool_name=capability.name,
                arguments=payload,
            )
        except ExternalWriteApprovalError as error:
            denial = str(error)
        if denial is not None:
            return self._fail(
                capability.name,
                STATUS_ERROR,
                f"工具调用未被授权：{capability.name}（{denial}）",
                error_code=ErrorCode.TOOL_NOT_AUTHORIZED,
            )
        return None

    @staticmethod
    def _protect_remote_outcome(
        access: ToolAccess, name: str, outcome: ToolCallResult
    ) -> ToolCallResult:
        if access not in {ToolAccess.EXTERNAL_READ, ToolAccess.EXTERNAL_WRITE} or not outcome.observation:
            return outcome
        return replace(
            outcome,
            observation=wrap_untrusted_tool_observation(name, outcome.observation),
        )

    def _fail(
        self,
        name: str,
        status: str,
        observation: str,
        *,
        error_code: ErrorCode,
        retryable: bool = False,
    ) -> ToolCallResult:
        self.hooks.trigger(
            ON_TOOL_ERROR,
            {
                "tool": name,
                "error": observation,
                "error_code": error_code.value,
                "retryable": retryable,
            },
        )
        return ToolCallResult(
            observation=observation,
            status=status,
            error_code=error_code.value,
            retryable=retryable,
        )
