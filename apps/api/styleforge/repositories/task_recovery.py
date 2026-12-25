"""A durable, owner-scoped recovery queue. Only explicit redelivery executes a turn."""

import json
import logging
import uuid
from contextvars import ContextVar
from dataclasses import dataclass

from fastapi import HTTPException
from styleforge.common.backoff import delay
from styleforge.common.observability import observability
from styleforge.models.task import TaskExecutionInput

MAX_ATTEMPTS = 3
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Ticket:
    job_id: str
    attempt: int


current_ticket = ContextVar("task_recovery_ticket", default=None)


def _admit_session(c, user, session):
    """Serialize admission only. Never hold a transaction while the model runs."""
    if not session:
        return
    acquired = c.execute(
        "SELECT pg_try_advisory_xact_lock(hashtextextended(%s, 0))",
        ("task-session:" + session,),
    ).fetchone()[0]
    if not acquired or c.execute(
        "SELECT 1 FROM task_recovery WHERE user_id=%s AND session_id=%s AND state='running'",
        (user, session),
    ).fetchone():
        raise HTTPException(409, "当前会话已有任务执行中，请稍后重试")


def begin(c, request):
    if (
        request.session_id
        and not c.execute(
            "SELECT 1 FROM chat_sessions WHERE session_id=%s AND user_id=%s",
            (request.session_id, request.user_id),
        ).fetchone()
    ):
        raise HTTPException(404, "Chat session not found")
    if (
        request.session_id
        and request.requested_task_type is None
        and request.request.strip().startswith(("继续", "重试", "接着"))
    ):
        from styleforge.repositories.chat_repository import get_chat_session_context

        context = get_chat_session_context(c, request.user_id, request.session_id) or {}
        job = (context.get("master_pending") or {}).get("recovery_id")
        if (
            job
            and c.execute(
                "SELECT 1 FROM task_recovery WHERE job_id=%s AND user_id=%s AND session_id=%s AND state<>'resolved'",
                (job, request.user_id, request.session_id),
            ).fetchone()
        ):
            ticket, _, _ = claim(c, request.user_id, job)
            return ticket
    _admit_session(c, request.user_id, request.session_id)
    ticket = Ticket(str(uuid.uuid4()), 1)
    row = c.execute(
        """
        INSERT INTO task_recovery(job_id,user_id,session_id,root_key,fingerprint,input_json,state)
        VALUES (%s,%s,%s,%s,%s,%s,'running') ON CONFLICT DO NOTHING RETURNING job_id
        """,
        (
            ticket.job_id,
            request.user_id,
            request.session_id or None,
            request.idempotency_key,
            request.request_fingerprint(),
            request.model_dump_json(exclude={"location_context"}),
        ),
    ).fetchone()
    if not row:
        raise HTTPException(409, "任务已有执行记录，请从故障恢复页面查看")
    return ticket


def attach(c, run_id):
    from styleforge.orchestration.supervisor import turn_context

    ticket = current_ticket.get()
    if ticket and not (turn_context.get() or {}).get("worker"):
        c.execute(
            "UPDATE task_recovery SET run_id=%s WHERE job_id=%s AND attempts=%s AND state='running'",
            (run_id, ticket.job_id, ticket.attempt),
        )


def checkpoint(c, data):
    ticket = current_ticket.get()
    if ticket:
        c.execute(
            """UPDATE task_recovery SET checkpoint_json=%s,updated_at=now()
                    WHERE job_id=%s AND attempts=%s AND state='running'""",
            (json.dumps(data, ensure_ascii=False), ticket.job_id, ticket.attempt),
        )


def settle(c, ticket, fault="", retryable=False):
    if fault and fault != "partial":
        # Delivery can fail after business execution committed. Do not run it twice.
        committed = c.execute(
            """SELECT t.status,t.result_json FROM task_recovery q
            JOIN task_runs t ON t.run_id=q.run_id AND t.user_id=q.user_id
            WHERE q.job_id=%s AND q.attempts=%s AND q.state='running'
            AND t.status IN ('completed','needs_clarification','infeasible')""",
            (ticket.job_id, ticket.attempt),
        ).fetchone()
        if committed and not (json.loads(committed["result_json"] or "{}") or {}).get("degraded"):
            fault = ""
    if not fault:
        deleted = c.execute(
            """DELETE FROM task_recovery WHERE job_id=%s AND attempts=%s AND state='running'
                             AND (fault='' OR root_key='')""",
            (ticket.job_id, ticket.attempt),
        )
        if not deleted.rowcount:
            c.execute(
                """UPDATE task_recovery SET state='resolved',input_json='{}',checkpoint_json='{}',updated_at=now()
                         WHERE job_id=%s AND attempts=%s AND state='running'""",
                (ticket.job_id, ticket.attempt),
            )
        return
    state = "waiting" if retryable and ticket.attempt < MAX_ATTEMPTS else "dead"
    row = c.execute(
        """UPDATE task_recovery SET state=%s,fault=%s,updated_at=now(),
        available_at=now()+(%s*interval '1 second')
        WHERE job_id=%s AND attempts=%s AND state='running' RETURNING user_id""",
        (
            state,
            fault,
            delay(ticket.attempt, base=2, cap=60, jitter=False),
            ticket.job_id,
            ticket.attempt,
        ),
    ).fetchone()
    if row:
        if state == "waiting":
            count = c.execute(
                """SELECT count(*) FROM task_recovery WHERE user_id=%s
                AND state IN ('waiting','dead') AND updated_at>now()-interval '5 minutes'""",
                (row["user_id"],),
            ).fetchone()[0]
            if count == 3:
                log.warning("task_recovery_alert threshold=3 window_seconds=300")
        observability.record_operation(
            "task_recovery_failure",
            success=False,
            retryable=state == "waiting",
            component="recovery",
            error_code=fault,
        )
        if state == "dead":
            log.error(
                "task_dead_letter job_id=%s fault=%s attempts=%s",
                ticket.job_id,
                fault,
                ticket.attempt,
            )


def sweep(c, user=None):
    # A completed run may have crashed between result commit and HTTP delivery.
    rows = c.execute(
        """SELECT q.job_id,q.attempts,t.status,t.result_json FROM task_recovery q
      LEFT JOIN task_runs t ON t.run_id=q.run_id AND t.user_id=q.user_id
      WHERE q.state='running' AND q.updated_at < now()-interval '15 minutes'
        AND (%s::text IS NULL OR q.user_id=%s) FOR UPDATE OF q SKIP LOCKED""",
        (user, user),
    ).fetchall()
    for r in rows:
        ticket = Ticket(r["job_id"], r["attempts"])
        if r["status"] in {"completed", "needs_clarification", "infeasible"} and not (
            json.loads(r["result_json"] or "{}") or {}
        ).get("degraded"):
            settle(c, ticket)
        else:
            settle(c, ticket, "interrupted", True)


def _lock(c, user, job):
    row = c.execute(
        """SELECT *,available_at<=now() AS ready FROM task_recovery
                 WHERE user_id=%s AND job_id=%s FOR UPDATE""",
        (user, job),
    ).fetchone()
    if not row:
        raise HTTPException(404, "任务不存在")
    return row


def manage(c, user, job, action):
    row = _lock(c, user, job)
    if row["state"] not in {"waiting", "dead"}:
        raise HTTPException(409, "任务状态已变化")
    if action == "dismiss":
        if row["session_id"]:
            from styleforge.repositories.chat_repository import (
                get_chat_session_context,
                set_chat_session_context,
            )

            c.execute(
                "SELECT session_id FROM chat_sessions WHERE user_id=%s AND session_id=%s FOR UPDATE",
                (user, row["session_id"]),
            )
            state = get_chat_session_context(c, user, row["session_id"]) or {}
            if (state.get("master_pending") or {}).get("recovery_id") == job:
                state.pop("master_pending", None)
                set_chat_session_context(c, user, row["session_id"], state)
        c.execute("DELETE FROM task_recovery WHERE job_id=%s", (job,))
    elif action == "requeue" and row["state"] == "dead":
        c.execute(
            "UPDATE task_recovery SET state='waiting',attempts=0,updated_at=now(),available_at=now() WHERE job_id=%s",
            (job,),
        )
    else:
        raise HTTPException(409, "该任务不能重新入队")


def claim(c, user, job):
    row = _lock(c, user, job)
    if row["state"] != "waiting" or not row["ready"]:
        raise HTTPException(409, "任务尚未到重试时间或状态已变化")
    task = TaskExecutionInput.model_validate_json(row["input_json"])
    if task.user_id != user:
        raise HTTPException(403, "任务归属不一致")
    _admit_session(c, user, row["session_id"])
    saved = json.loads(row["checkpoint_json"])
    if saved and row["session_id"]:
        from styleforge.repositories.chat_repository import get_chat_session_context

        state = get_chat_session_context(c, user, row["session_id"]) or {}
        other = (state.get("master_pending") or {}).get("recovery_id")
        if other and other != job:
            raise HTTPException(409, "当前会话还有更新的任务，请先完成该任务")
    ticket = Ticket(job, row["attempts"] + 1)
    c.execute(
        """UPDATE task_recovery SET state='running',attempts=attempts+1,run_id='',updated_at=now()
                 WHERE job_id=%s""",
        (job,),
    )
    return (
        ticket,
        task.model_copy(update={"idempotency_key": "recover-" + str(uuid.uuid4())}),
        saved,
    )


def listing(c, user):
    sweep(c, user)
    rows = c.execute(
        """SELECT job_id, state, attempts,fault,updated_at,
            GREATEST(0,ceil(extract(epoch from available_at-now())))::int AS wait_seconds,
            input_json,checkpoint_json FROM task_recovery
            WHERE user_id=%s AND state IN ('waiting','dead') ORDER BY updated_at DESC LIMIT 100""",
        (user,),
    )
    items = []
    for r in rows:
        item = dict(r)
        item["request"] = json.loads(item.pop("input_json"))["request"][:100]
        item["completed_steps"] = len(json.loads(item.pop("checkpoint_json")).get("done", []))
        items.append(item)
    counts = c.execute(
        """SELECT count(*) FILTER(WHERE state='dead') AS dead,
        count(*) FILTER(WHERE state='waiting') AS waiting,
        count(*) FILTER(WHERE updated_at>now()-interval '5 minutes') AS recent
        FROM task_recovery WHERE user_id=%s AND state IN ('waiting','dead')""",
        (user,),
    ).fetchone()
    return {"items": items, **dict(counts), "alert": bool(counts["dead"] or counts["recent"] >= 3)}


def metrics(c):
    rows = c.execute("SELECT state,count(*) AS n FROM task_recovery GROUP BY state")
    counts = {r["state"]: r["n"] for r in rows}
    return "# TYPE styleforge_recovery_jobs gauge\n" + "".join(
        f'styleforge_recovery_jobs{{state="{state}"}} {counts.get(state, 0)}\n'
        for state in ("waiting", "dead", "running")
    )
