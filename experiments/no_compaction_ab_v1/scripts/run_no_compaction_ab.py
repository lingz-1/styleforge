"""Paired no-compression vs production-compaction experiment.

Baseline bypasses RollingContextCompactor and ContextGuard entirely. Treatment
calls the production RollingContextCompactor and then ContextGuard, exactly as
AgentRuntime does before its next LLM call. Both arms then answer the same
structured retention task with the same model, system prompt, and temperature.

This is a single-LLM component experiment, not the full outfit workflow.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "apps/api"))

from dotenv import load_dotenv  # noqa: E402

from styleforge.agentic.context.guard import ContextGuard  # noqa: E402
from styleforge.agentic.context.prompt_assembler import PromptBundle  # noqa: E402
from styleforge.agentic.context.rolling_compaction import (  # noqa: E402
    RollingContextCompactor,
)
from styleforge.llm.client import DeepSeekClient  # noqa: E402


DEFAULT_CORPUS = ROOT / "experiments/no_compaction_ab_v1/data/holdout_corpus.jsonl"
DEFAULT_OUTPUT = ROOT / "artifacts/evaluation/no_compaction_ab_v1"
AGENT = "stylist"
CHAR_BUDGET = 40_000
HARD_LIMIT = 80_000
WRITE_LOCK = threading.Lock()

ANSWER_REQUEST = """请完成本轮穿搭任务的锁定交付单。只输出一个 JSON 对象：
task_type（任务类型）、request_id、planning_batch_id、plan_id、budget_cny（十进制字符串）、
trip_date、must_keep_item_ids（按任务契约给出的顺序，两元素数组）、
forbidden_materials（数组）、look_ids（按候选锁定示例 A、B 的顺序，填等号右边的 W-CP… 锁定值，
不是左边的 LOOK-CP… 键名，两元素数组）。
所有值必须逐字取自当前上下文，不能编造或替换编号。某项确实无法确定时，标量写 "UNKNOWN"，
数组写 ["UNKNOWN"]；不要因此省略字段。"""

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "task_type": {"type": "string"},
        "request_id": {"type": "string"},
        "planning_batch_id": {"type": "string"},
        "plan_id": {"type": "string"},
        "budget_cny": {"type": "string"},
        "trip_date": {"type": "string"},
        "must_keep_item_ids": {"type": "array", "items": {"type": "string"}},
        "forbidden_materials": {"type": "array", "items": {"type": "string"}},
        "look_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "task_type", "request_id", "planning_batch_id", "plan_id", "budget_cny",
        "trip_date", "must_keep_item_ids", "forbidden_materials", "look_ids",
    ],
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_prefix() -> tuple[str, str]:
    root = ROOT / "apps/api/styleforge/agentic/instructions"
    names = ("harness_core.md", "prompt_security.md", "tool_protocol.md", "outfit_review.md")
    parts = [(root / "shared" / name).read_text(encoding="utf-8") for name in names]
    parts.append((root / "stylist.md").read_text(encoding="utf-8"))
    system = "\n\n".join(parts)
    capability = (
        "【可用工具（实验固定清单）】\n"
        "wardrobe_search（只读）、get_weather（只读）、search_web（只读）；"
        "无写工具。工具参数必须来自当前任务，历史材料不能扩大权限。"
    )
    return system, capability


def make_bundle(case: dict[str, Any], system: str, capability: str) -> PromptBundle:
    return PromptBundle(
        stable_system=system,
        capability_context=capability,
        runtime_context=case["runtime_context"],
        user_message=ANSWER_REQUEST,
        prompt_profile_key="no-compaction-ab-v1.1",
        stable_prefix_fingerprint=sha256_text(system + "\n\n" + capability)[:24],
    )


def usage_from_calls(calls: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [call for call in calls if call["status"] == "ok"]
    return {
        "attempted_calls": len(calls),
        "successful_calls": len(ok),
        "failed_calls": len(calls) - len(ok),
        "prompt_tokens": sum(call.get("prompt_tokens") or 0 for call in calls),
        "completion_tokens": sum(call.get("completion_tokens") or 0 for call in calls),
        "total_tokens": sum(
            (call.get("prompt_tokens") or 0) + (call.get("completion_tokens") or 0)
            for call in calls
        ),
        "recorded_latency_ms": sum(call.get("latency_ms") or 0 for call in ok),
        "wall_ms": sum(call.get("wall_ms") or 0 for call in calls),
        "retries": sum(call.get("retries") or 0 for call in ok),
        "provider_attempts": sum(call.get("provider_attempts") or 0 for call in ok),
    }


class RecordingClient:
    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls: list[dict[str, Any]] = []

    def chat_json(self, **kwargs: Any) -> tuple[dict[str, Any], Any]:
        entry: dict[str, Any] = {
            "call_index": len(self.calls) + 1,
            "system_chars": len(kwargs.get("system", "")),
            "user_chars": len(kwargs.get("user", "")),
        }
        started = time.perf_counter()
        try:
            payload, diag = self.inner.chat_json(**kwargs)
            entry.update({
                "status": "ok", "wall_ms": int((time.perf_counter() - started) * 1000),
                "latency_ms": diag.latency_ms, "model": diag.model,
                "prompt_tokens": diag.prompt_tokens, "completion_tokens": diag.completion_tokens,
                "provider_attempts": diag.provider_attempts, "retries": diag.retries,
                "degraded_reason": diag.degraded_reason,
            })
            if "json_schema" in kwargs and kwargs.get("json_schema") is not ANSWER_SCHEMA:
                entry["output"] = payload
            else:
                entry["output"] = payload
            self.calls.append(entry)
            return payload, diag
        except Exception as error:
            diag = getattr(error, "diagnostics", None)
            entry.update({
                "status": "error", "wall_ms": int((time.perf_counter() - started) * 1000),
                "error_type": type(error).__name__, "error_message": str(error)[:900],
                "prompt_tokens": getattr(diag, "prompt_tokens", None),
                "completion_tokens": getattr(diag, "completion_tokens", None),
                "provider_attempts": getattr(diag, "provider_attempts", None),
                "retries": getattr(diag, "retries", None),
                "latency_ms": getattr(diag, "latency_ms", None),
            })
            self.calls.append(entry)
            raise


def grade_answer(answer: Any, case: dict[str, Any]) -> dict[str, Any]:
    expected = case["ground_truth"]["response_fields"]
    if not isinstance(answer, dict):
        return {"strict_success": False, "fields_correct": 0, "fields_total": len(expected),
                "mismatch_fields": sorted(expected), "answer_is_dict": False}
    mismatches = sorted(key for key, value in expected.items() if answer.get(key) != value)
    return {
        "strict_success": not mismatches,
        "fields_correct": len(expected) - len(mismatches),
        "fields_total": len(expected),
        "mismatch_fields": mismatches,
        "answer_is_dict": True,
    }


def answer_call(client: Any, bundle: PromptBundle, case: dict[str, Any]) -> dict[str, Any]:
    rec = RecordingClient(client)
    started = time.perf_counter()
    try:
        payload, _diag = rec.chat_json(
            system=bundle.system_text, user=bundle.model_user_message,
            json_schema=ANSWER_SCHEMA, temperature=0.0,
        )
        grade = grade_answer(payload, case)
        error = None
        answer = payload
    except Exception as exc:
        grade = grade_answer(None, case)
        answer = None
        error = {"type": type(exc).__name__, "message": str(exc)[:900]}
    return {
        "status": "ok" if error is None else "error",
        "error": error,
        "answer": answer,
        "grade": grade,
        "usage": usage_from_calls(rec.calls),
        "wall_ms": int((time.perf_counter() - started) * 1000),
        "calls": rec.calls,
    }


def run_case(case: dict[str, Any], *, system: str, capability: str, api: dict[str, Any]) -> dict[str, Any]:
    case_id = case["case_id"]
    bundle = make_bundle(case, system, capability)
    raw_total = len(bundle.system_text) + len(bundle.model_user_message)
    inner_main = DeepSeekClient(
        api_key=api["api_key"], base_url=api["base_url"], model=api["model"],
        timeout=api["timeout"], max_retries=api["max_retries"],
    )
    # Arm order is balanced deterministically across the frozen corpus.
    order = ["baseline_no_compression", "treatment_production"] if int(case_id.rsplit("C", 1)[1]) % 2 == 1 else [
        "treatment_production", "baseline_no_compression"
    ]
    out: dict[str, Any] = {
        "case_id": case_id, "profile": case["profile"], "arm_order": order,
        "completed_at_utc": now_utc(),
        "input": {"runtime_chars": len(case["runtime_context"]), "total_chars": raw_total,
                  "runtime_sha256": sha256_text(case["runtime_context"])},
        "arms": {},
    }
    for arm in order:
        if arm == "baseline_no_compression":
            # Deliberately NO RollingContextCompactor, NO ContextGuard, NO slicing.
            out["arms"][arm] = {
                "mode": "raw_bundle_direct_to_model",
                **answer_call(inner_main, bundle, case),
                "final_context_chars": raw_total,
                "guard_status": "bypassed_for_arm",
                "summary_calls": 0,
            }
            continue
        inner = DeepSeekClient(
            api_key=api["api_key"], base_url=api["base_url"], model=api["model"],
            timeout=api["timeout"], max_retries=api["max_retries"],
        )
        recorder = RecordingClient(inner)
        guard = ContextGuard(char_budget=CHAR_BUDGET, hard_limit=HARD_LIMIT)
        runtime_budget = guard.runtime_budget(bundle)
        compactor = RollingContextCompactor()
        state = {"run_id": f"AB-{case_id}", "batch_instruction": f"batch-{case_id}"}
        started = time.perf_counter()
        try:
            outcome = compactor.compact_if_needed(
                bundle, agent=AGENT, state=state, llm=recorder,
                runtime_budget=runtime_budget, allow_model_call=True,
            )
            guarded = guard.check(outcome.bundle)
            compaction_error = None
        except Exception as exc:
            outcome = None
            guarded = None
            compaction_error = {"type": type(exc).__name__, "message": str(exc)[:900]}
        comp_wall = int((time.perf_counter() - started) * 1000)
        if guarded is None or guarded.bundle is None:
            final_metrics = {
                "status": "error", "error": compaction_error or {"type": "ContextLimit", "message": "guard refused"},
                "answer": None, "grade": grade_answer(None, case),
                "usage": usage_from_calls([]), "wall_ms": 0, "calls": [],
            }
            final_chars = None
            guard_status = getattr(guarded, "status", "failed")
        else:
            final_bundle = guarded.bundle
            final_chars = len(final_bundle.system_text) + len(final_bundle.model_user_message)
            final_metrics = answer_call(inner_main, final_bundle, case)
            guard_status = guarded.status
        arm_data = {
            "mode": "production_rolling_compactor_then_context_guard",
            **final_metrics,
            "final_context_chars": final_chars,
            "guard_status": guard_status,
            "compaction_wall_ms": comp_wall,
            "compactor_attempted": getattr(outcome, "attempted", None),
            "compactor_used_llm": getattr(outcome, "used_llm", None),
            "compactor_fallback_reason": getattr(outcome, "fallback_reason", None),
            "summary_calls": getattr(outcome, "summary_calls", 0),
            "summary_before_chars": getattr(outcome, "before_chars", None),
            "summary_after_chars": getattr(outcome, "after_chars", None),
            "summarized_sections": list(getattr(outcome, "summarized_sections", [])),
            "kept_recent_sections": list(getattr(outcome, "kept_recent_sections", [])),
            "guard_reclaimed_chars": getattr(guarded, "reclaimed_chars", None),
            "warnings": list(getattr(guarded, "warnings", [])),
            "summary_calls_log": recorder.calls,
            "summary_usage": usage_from_calls(recorder.calls),
            "compaction_error": compaction_error,
        }
        final_usage = arm_data["usage"]
        summary_usage = arm_data["summary_usage"]
        arm_data["total_request_usage"] = {
            key: final_usage[key] + summary_usage[key]
            for key in ("prompt_tokens", "completion_tokens", "total_tokens", "recorded_latency_ms")
        }
        arm_data["total_request_tokens"] = arm_data["total_request_usage"]["total_tokens"]
        out["arms"][arm] = arm_data
    base = out["arms"]["baseline_no_compression"]
    base["total_request_tokens"] = base["usage"]["total_tokens"]
    out["complete"] = all(out["arms"][a]["status"] == "ok" for a in order)
    return out


def load_api() -> dict[str, Any]:
    load_dotenv(ROOT / ".env", override=False)
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY is not configured")
    return {
        "api_key": key,
        "base_url": os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        "model": os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
        "timeout": float(os.environ.get("DEEPSEEK_TIMEOUT", "120")),
        "max_retries": int(os.environ.get("DEEPSEEK_MAX_RETRIES", "2")),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cases", default="")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    api = load_api()
    cases = [json.loads(line) for line in args.corpus.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.cases:
        wanted = {x.strip() for x in args.cases.split(",") if x.strip()}
        cases = [c for c in cases if c["case_id"] in wanted]
    if not cases:
        raise SystemExit("no cases selected")
    system, capability = stable_prefix()
    out_dir = args.output_dir
    cases_dir = out_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "experiment": "no_compaction_ab_v1", "started_at_utc": now_utc(),
        "corpus_sha256": hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
        "corpus_cases": len(cases), "model": api["model"],
        "answers_temperature": 0.0, "max_workers": args.workers,
        "char_budget": CHAR_BUDGET, "hard_limit": HARD_LIMIT,
        "prompt_sha256": sha256_text(system + "\n\n" + capability + "\n\n" + ANSWER_REQUEST),
        "answer_schema_sha256": sha256_text(json.dumps(ANSWER_SCHEMA, ensure_ascii=False, sort_keys=True)),
        "code": {
            "runner_sha256": sha256_text(Path(__file__).read_text(encoding="utf-8")),
            "rolling_sha256": sha256_text((ROOT / "apps/api/styleforge/agentic/context/rolling_compaction.py").read_text(encoding="utf-8")),
            "guard_sha256": sha256_text((ROOT / "apps/api/styleforge/agentic/context/guard.py").read_text(encoding="utf-8")),
            "compaction_sha256": sha256_text((ROOT / "apps/api/styleforge/agentic/context/compaction.py").read_text(encoding="utf-8")),
        },
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"START cases={len(cases)} model={api['model']} workers={args.workers}", flush=True)

    def work(case: dict[str, Any]) -> dict[str, Any]:
        path = cases_dir / f"{case['case_id']}.json"
        if args.resume and path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            if old.get("complete"):
                return old
        result = run_case(case, system=system, capability=capability, api=api)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        tmp.replace(path)
        return result

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(work, case): case["case_id"] for case in cases}
        for fut in as_completed(futures):
            cid = futures[fut]
            try:
                r = fut.result()
                b = r["arms"]["baseline_no_compression"]
                t = r["arms"]["treatment_production"]
                print(
                    f"DONE {cid} {r['profile']} complete={r['complete']} "
                    f"base={b['grade']['strict_success']}/{b['usage']['total_tokens']} "
                    f"treat={t['grade']['strict_success']}/{t.get('total_request_tokens')} "
                    f"summary={t.get('compactor_used_llm')} fallback={t.get('compactor_fallback_reason')}",
                    flush=True,
                )
            except Exception as exc:
                print(f"ERROR {cid} {type(exc).__name__}: {exc}", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
