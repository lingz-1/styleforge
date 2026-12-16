"""Evaluation-only simulation of denied wardrobe access.

Production tasks always use the authenticated user's wardrobe. Permission
denial exists solely as an evaluation condition.
"""
from __future__ import annotations

import re
from typing import Any

from styleforge.models.task import TaskExecutionInput
from styleforge.models.task_session import task_session_from_context
from styleforge.orchestration.task_router import TaskType, build_task_route
from styleforge.repositories.database import database_session
from styleforge.repositories.task_run_repository import finish_task_run, start_task_run
from styleforge.workflow.task_workflow import MultiTaskWorkflow


WARDROBE_PERMISSION_FIELD = "wardrobe_read_permission"
_DENY_READ = re.compile(
    r"(?:不要|不想|不用|别|禁止|不许|不准|不能|不允许|无需|不需要|不可以)"
    r"(?:再|让你|你|去|直接|先|擅自|调用工具)*"
    r"(?:读(?:取)?|查(?:看|询)?|访问|用|使用|调取|翻|看|检索|扫描|参考)"
    r"(?:一下|我(?:的)?|个人|已有|现有|我的个人)*(?:衣柜|衣橱|有什么|有哪些衣服)"
)
_GRANT_READ = re.compile(
    r"(?:我)?(?:同意|允许|可以|授权)(?:你)?(?:读取|查看|访问|使用|看)"
    r"(?:我的|我)?(?:衣柜|衣橱)[。！!]?"
)


def should_deny_wardrobe_read(
    request: str,
    pending_field: str = "",
) -> bool:
    text = re.sub(r"\s+", "", request or "")
    if _DENY_READ.search(text):
        return True
    if pending_field != WARDROBE_PERMISSION_FIELD:
        return False
    return not bool(_GRANT_READ.fullmatch(text))


def evaluation_denial_kind(task: TaskExecutionInput, state: Any) -> TaskType:
    if task.requested_task_type:
        return task.requested_task_type
    text = task.request
    if re.search(r"缺|盘点|精简", text):
        return TaskType.WARDROBE_GAP
    if task.candidate_item or re.search(r"值得买|值不值|搭不搭|兼容", text):
        return TaskType.WARDROBE_COMPATIBILITY
    if state and state.task_type:
        return TaskType(state.task_type)
    return TaskType.OUTFIT_RECOMMEND


class EvalMultiTaskWorkflow(MultiTaskWorkflow):
    """Wrap production execution with an opt-in benchmark-only denial gate."""

    def execute(
        self,
        task_input: TaskExecutionInput,
        *,
        session_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        state = task_session_from_context(session_context)
        pending = getattr(state, "pending_field", "")
        if not should_deny_wardrobe_read(task_input.request, pending):
            return super().execute(task_input, session_context=session_context)
        kind = evaluation_denial_kind(task_input, state)
        route = build_task_route(
            kind,
            reason="evaluation:wardrobe_read_denied",
            extracted={"pending_field": WARDROBE_PERMISSION_FIELD},
        )
        question = (
            "本轮为评测模拟未授权读取衣橱，无法根据已有衣物做判断。"
            "你愿意提供相关单品信息，还是允许读取衣橱？"
        )
        result = {
            "status": "needs_clarification",
            "message": question,
            "clarification_question": question,
        }
        diagnostics = {"evaluation_wardrobe_read_denied": True}
        with database_session(self.database_path) as connection:
            run_id = start_task_run(
                connection,
                user_id=task_input.user_id,
                task_type=kind,
                request=task_input.request,
                idempotency_key=task_input.idempotency_key,
                request_fingerprint=task_input.request_fingerprint(),
            )
            finish_task_run(
                connection,
                run_id=run_id,
                status=result["status"],
                context_pack={},
                result=result,
                diagnostics=diagnostics,
            )
        return {
            "run_id": run_id,
            "user_id": task_input.user_id,
            "request": task_input.request,
            "task_type": kind.value,
            "route": route.to_dict(),
            "status": result["status"],
            "result": result,
            "context_pack": {},
            "diagnostics": diagnostics,
            "selected_subgraph": "evaluation_wardrobe_policy",
            "trace": [],
            "llm_enabled": False,
            "llm_call_count": 0,
            "llm_usage": self._usage_payload({}, memory_scheduled=False),
        }
