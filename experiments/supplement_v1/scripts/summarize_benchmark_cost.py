"""Summarize recorded LLM token usage and provider latency for formal locked144.

Important scope: latency_ms is the provider/LLM layer's recorded latency, not
end-to-end HTTP/client wall-clock time. Background memory extraction has no
observed token accounting and is excluded. No paid API calls are made here.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LOCKED = ROOT / "artifacts" / "evaluation" / "public582_v1" / "locked144_01" / "locked"
DEFAULT_OUT = ROOT / "artifacts" / "evaluation" / "supplement_v1" / "cost"


def pct(values: list[float], q: float) -> float | None:
    return round(float(np.percentile(values, q)), 3) if values else None


def distribution(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "sum": round(float(sum(values)), 3),
        "mean": round(float(np.mean(values)), 3),
        "min": round(float(min(values)), 3),
        "p50": pct(values, 50),
        "p90": pct(values, 90),
        "p95": pct(values, 95),
        "p99": pct(values, 99),
        "max": round(float(max(values)), 3),
        "percentile_method": "numpy.percentile linear interpolation",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--locked-dir", type=Path, default=DEFAULT_LOCKED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    locked = args.locked_dir.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    execution_paths = sorted(p for p in locked.glob("FORMAL-*.json") if not p.name.endswith(".judge.json"))
    judge_paths = sorted(locked.glob("FORMAL-*.judge.json"))
    if not execution_paths or len(execution_paths) != len(judge_paths):
        raise RuntimeError(f"expected paired records, got {len(execution_paths)} execution and {len(judge_paths)} judge")

    exec_rows: list[dict] = []
    judge_rows: list[dict] = []
    by_agent: dict[str, dict] = defaultdict(lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "latency_ms": 0.0})
    by_method: dict[str, dict] = defaultdict(lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "latency_ms": 0.0})
    statuses: dict[str, int] = defaultdict(int)
    method_statuses: dict[str, int] = defaultdict(int)
    incomplete_diag = 0
    background_scheduled = 0
    turns_total = 0
    for path in execution_paths:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if len(doc.get("results", [])) != 1:
            raise RuntimeError(f"unexpected execution envelope: {path.name} status={doc.get('status')}")
        result = doc["results"][0]
        case_id = result["case_id"]
        if case_id != path.stem:
            raise RuntimeError(f"case id mismatch in {path.name}")
        usage_rows = []
        for turn in result["turns"]:
            turns_total += 1
            payload = turn.get("assistant_payload") or {}
            usage = payload.get("llm_usage") or {}
            foreground = usage.get("foreground") or {}
            if foreground:
                usage_rows.append(foreground)
            background = usage.get("background") or {}
            if isinstance(background, dict) and background.get("memory_extraction_scheduled"):
                background_scheduled += 1
        tokens = {"prompt": 0, "completion": 0, "total": 0, "latency_ms": 0.0, "logical_calls": 0, "provider_attempts": 0, "retries": 0}
        for fg in usage_rows:
            if not fg.get("provider_diagnostics_complete", True):
                incomplete_diag += 1
            tokens["prompt"] += int(fg.get("prompt_tokens") or 0)
            tokens["completion"] += int(fg.get("completion_tokens") or 0)
            tokens["total"] += int(fg.get("total_tokens") or 0)
            tokens["latency_ms"] += float(fg.get("latency_ms") or 0)
            tokens["logical_calls"] += int(fg.get("logical_calls") or 0)
            tokens["provider_attempts"] += int(fg.get("provider_attempts") or 0)
            tokens["retries"] += int(fg.get("provider_retries") or 0)
            for call in fg.get("call_timings") or []:
                status = str(call.get("status", ""))
                statuses[status] += 1
                method_statuses[f"{call.get('method', '')}|{status}"] += 1
                for target, key in ((by_agent, call.get("agent", "")), (by_method, call.get("method", ""))):
                    row = target[key]
                    row["calls"] += 1
                    row["prompt_tokens"] += int(call.get("prompt_tokens") or 0)
                    row["completion_tokens"] += int(call.get("completion_tokens") or 0)
                    row["total_tokens"] += int(call.get("prompt_tokens") or 0) + int(call.get("completion_tokens") or 0)
                    row["latency_ms"] += float(call.get("duration_ms") or 0)
        exec_rows.append({"case_id": case_id, "turns": len(result["turns"]), **tokens})

    judge_failures = 0
    for path in judge_paths:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if len(doc.get("results", [])) != 1:
            judge_failures += 1
            continue
        result = doc["results"][0]
        judge = result.get("judge") or {}
        diag = judge.get("diagnostics") or {}
        if not diag:
            judge_failures += 1
            continue
        judge_rows.append(
            {
                "case_id": result.get("case_id"),
                "status": result.get("status"),
                "prompt_tokens": int(diag.get("prompt_tokens") or 0),
                "completion_tokens": int(diag.get("completion_tokens") or 0),
                "total_tokens": int(diag.get("prompt_tokens") or 0) + int(diag.get("completion_tokens") or 0),
                "latency_ms": float(diag.get("latency_ms") or 0),
                "provider_attempts": int(diag.get("provider_attempts") or 0),
                "retries": int(diag.get("retries") or 0),
                "model": diag.get("model"),
                "degraded_reason": diag.get("degraded_reason", ""),
            }
        )
    if judge_failures:
        raise RuntimeError(f"judge records without diagnostics: {judge_failures}")
    for row in by_agent.values():
        row["latency_ms"] = round(row["latency_ms"], 3)
    for row in by_method.values():
        row["latency_ms"] = round(row["latency_ms"], 3)
    gen = {
        "cases": len(exec_rows),
        "turns": turns_total,
        "logical_calls": sum(r["logical_calls"] for r in exec_rows),
        "provider_attempts": sum(r["provider_attempts"] for r in exec_rows),
        "provider_retries": sum(r["retries"] for r in exec_rows),
        "prompt_tokens": sum(r["prompt"] for r in exec_rows),
        "completion_tokens": sum(r["completion"] for r in exec_rows),
        "total_tokens": sum(r["total"] for r in exec_rows),
        "note": "foreground/task-generation LLM calls; excludes unobserved background memory extraction",
    }
    judge = {
        "cases": len(judge_rows),
        "logical_calls": len(judge_rows),
        "provider_attempts": sum(r["provider_attempts"] for r in judge_rows),
        "provider_retries": sum(r["retries"] for r in judge_rows),
        "prompt_tokens": sum(r["prompt_tokens"] for r in judge_rows),
        "completion_tokens": sum(r["completion_tokens"] for r in judge_rows),
        "total_tokens": sum(r["total_tokens"] for r in judge_rows),
        "models": sorted({r["model"] for r in judge_rows}),
        "degraded_reason_nonempty": sum(bool(r["degraded_reason"]) for r in judge_rows),
    }
    report = {
        "schema_version": "supplement_cost_formal_locked144_v1",
        "source_dir": str(locked),
        "source_execution_sha256": {},
        "generation": gen,
        "judge": judge,
        "generation_plus_judge_tokens": gen["total_tokens"] + judge["total_tokens"],
        "latency_scope": "LLM provider/recorded call latency only; not end-to-end wall-clock",
        "generation_per_case": {
            "prompt_tokens": distribution([r["prompt"] for r in exec_rows]),
            "completion_tokens": distribution([r["completion"] for r in exec_rows]),
            "total_tokens": distribution([r["total"] for r in exec_rows]),
            "logical_calls": distribution([r["logical_calls"] for r in exec_rows]),
            "latency_ms": distribution([r["latency_ms"] for r in exec_rows]),
        },
        "judge_per_case": {
            "prompt_tokens": distribution([r["prompt_tokens"] for r in judge_rows]),
            "completion_tokens": distribution([r["completion_tokens"] for r in judge_rows]),
            "total_tokens": distribution([r["total_tokens"] for r in judge_rows]),
            "latency_ms": distribution([r["latency_ms"] for r in judge_rows]),
        },
        "generation_by_agent": dict(sorted(by_agent.items())),
        "generation_by_method": dict(sorted(by_method.items())),
        "generation_call_statuses": dict(statuses),
        "generation_method_statuses": dict(method_statuses),
        "incomplete_provider_diagnostics_turns": incomplete_diag,
        "background_memory_scheduled_entries": background_scheduled,
        "judge_reported_failures": judge_failures,
        "generation_per_case_rows": sorted(exec_rows, key=lambda x: x["case_id"]),
        "judge_per_case_rows": sorted(judge_rows, key=lambda x: x["case_id"]),
    }
    out = output / "formal_locked144_cost.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {key: report[key] for key in ("generation", "judge", "generation_plus_judge_tokens", "generation_per_case", "judge_per_case", "generation_call_statuses", "incomplete_provider_diagnostics_turns")}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
