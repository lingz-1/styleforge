"""Grade and summarize the paired full-vs-compact wardrobe-context experiment.

Run after ``run_context_ab.py`` has produced merged ``execution.json`` and
``judge.json`` files. The 144 locked cases are used here as a post-hoc
diagnostic. This does not turn them into new unseen held-out evidence.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "experiments/supplement_v1"
OUT = ROOT / "artifacts/evaluation/supplement_v1/context_ab"
SUPP = ROOT / "artifacts/evaluation/supplement_v1"
MANIFEST = ROOT / "artifacts/evaluation/public582_v1/locked144_01/locked.json"
ARTIFACTS = ROOT / "artifacts/evaluation/public582_v1/locked144_01/locked_artifacts.json"
for p in (ROOT, ROOT / "apps/api"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from evals.benchmark_v1.pilot.grade_report import grade_report  # noqa: E402


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def mean_pct(values: list[float]) -> dict[str, float]:
    if not values:
        return {"n": 0}
    a = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(a)), "mean": float(a.mean()), "median": float(np.median(a)),
        "p90": float(np.percentile(a, 90)), "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)), "min": float(a.min()), "max": float(a.max()),
    }


def mcnemar_exact(full_true_compact_false: int, full_false_compact_true: int) -> float:
    n = full_true_compact_false + full_false_compact_true
    if not n:
        return 1.0
    k = min(full_true_compact_false, full_false_compact_true)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2.0 * tail)


def bootstrap_diff_ci(full: list[float], compact: list[float], seed: int = 20261216) -> dict[str, Any]:
    a, b = np.asarray(full, dtype=np.float64), np.asarray(compact, dtype=np.float64)
    if not len(a) or len(a) != len(b):
        return {"n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(5000, len(a)))
    means = (b[idx] - a[idx]).mean(axis=1)
    return {
        "n": int(len(a)), "mean_diff_compact_minus_full": float((b - a).mean()),
        "median_diff": float(np.median(b - a)), "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)), "bootstrap_resamples": 5000,
    }


def collect_per_case_rows(arm: str, manifest_cases: dict[str, dict], grades: list[dict]) -> dict[str, dict]:
    exec_data = read_json(OUT / arm / "execution.json")
    grade_by_id = {str(g["case_id"]): g for g in grades}
    rows = {str(r["case_id"]): r for r in exec_data["results"]}
    sidecars = {}
    for path in sorted((OUT / arm / "cases").glob("*.context.json")):
        side = read_json(path)
        sidecars[str(side["case_id"])] = side
    out: dict[str, dict] = {}
    for cid, case in manifest_cases.items():
        if cid not in rows or cid not in grade_by_id or cid not in sidecars:
            continue
        row, side, grade = rows[cid], sidecars[cid], grade_by_id[cid]
        events = list((side.get("context_guard") or {}).get("events") or [])
        summary_chars = [int(x) for x in (side.get("wardrobe") or {}).get("summary_json_chars") or []]
        rendered_chars = [int(x) for x in (side.get("wardrobe") or {}).get("formatted_chars") or []]
        diag = {"logical_calls": 0, "provider_attempts": 0, "provider_retries": 0,
                "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "latency_ms": 0.0}
        by_agent: dict[str, dict] = defaultdict(lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "latency_ms": 0.0})
        incomplete_turns = 0
        for turn in row.get("turns") or []:
            payload = turn.get("assistant_payload") or {}
            # diagnostics.llm omits some foreground calls (for example the
            # semantic router); llm_usage.foreground is the complete meter
            # also used by summarize_benchmark_cost.py.
            llm = ((payload.get("llm_usage") or {}).get("foreground")) or {}
            if (llm.get("logical_calls") or llm.get("provider_attempts")) and llm.get("provider_diagnostics_complete") is not True:
                incomplete_turns += 1
            for key in diag:
                diag[key] += llm.get(key) or 0
            for agent, calls in (llm.get("by_agent") or {}).items():
                by_agent[agent]["calls"] += int(calls or 0)
            for timing in llm.get("call_timings") or []:
                if str(timing.get("status")) != "completed":
                    continue
                agent = str(timing.get("agent") or "unknown")
                by_agent[agent]["latency_ms"] += float(timing.get("duration_ms") or 0)
                by_agent[agent]["prompt_tokens"] += int(timing.get("prompt_tokens") or 0)
                by_agent[agent]["completion_tokens"] += int(timing.get("completion_tokens") or 0)
                by_agent[agent]["total_tokens"] += int(timing.get("prompt_tokens") or 0) + int(timing.get("completion_tokens") or 0)
        dims = dict(((grade.get("blind_judge") or {}).get("dimension_scores") or {}))
        quality = grade.get("task_quality") or {}
        out[cid] = {
            "case_id": cid, "task_type": case.get("task_type"),
            "execution_status": row.get("execution_status"), "terminal_status": grade.get("terminal_status"),
            "turns": len(row.get("turns") or []),
            "strict_task_success": grade.get("strict_task_success"),
            "business_task_success": grade.get("business_task_success"),
            "fully_graded": bool(grade.get("fully_graded")),
            "assertion_failures": [a.get("code") for a in grade.get("assertions") or [] if a.get("status") == "fail"],
            "quality_dimensions": dims,
            "quality_dimension_mean": statistics.mean(dims.values()) if dims else None,
            "mean_at_3": quality.get("mean_at_3"), "candidate_success_at_3": quality.get("candidate_success_at_3"),
            "tokens": dict(diag), "latency_ms": float(diag.get("latency_ms") or 0),
            "provider_diagnostics_incomplete_turns": incomplete_turns,
            "by_agent": dict(by_agent),
            "guard_calls": int((side.get("context_guard") or {}).get("calls") or 0),
            "guard_truncated_calls": int((side.get("context_guard") or {}).get("truncated_calls") or 0),
            "guard_events": events,
            "guard_reclaimed_chars": sum(int(e.get("reclaimed_chars") or 0) for e in events),
            "guard_raw_total_chars": sum(int(e.get("raw_total_chars") or 0) for e in events),
            "guard_kept_total_chars": sum(int(e.get("kept_total_chars") or 0) for e in events),
            "summary_calls": int((side.get("wardrobe") or {}).get("summary_calls") or 0),
            "summary_json_chars_max": max(summary_chars) if summary_chars else 0,
            "formatted_chars_max": max(rendered_chars) if rendered_chars else 0,
            "summary_rendered": bool(rendered_chars),
            "worker_wall_ms_including_seeding": side.get("worker_wall_ms_including_seeding"),
            "sidecar_error": side.get("error"),
        }
    return out


def aggregate_arm(arm: str, rows: dict[str, dict], grades: list[dict]) -> dict[str, Any]:
    ids = list(rows)
    all_tokens = ["prompt_tokens", "completion_tokens", "total_tokens", "logical_calls", "provider_attempts", "provider_retries"]
    totals = {k: sum(float(r["tokens"].get(k) or 0) for r in rows.values()) for k in all_tokens}
    by_type: dict[str, dict] = {}
    for task in sorted({r["task_type"] for r in rows.values()}):
        part = [r for r in rows.values() if r["task_type"] == task]
        by_type[task] = {
            "cases": len(part),
            "turns": sum(r["turns"] for r in part),
            "prompt_tokens": sum(r["tokens"]["prompt_tokens"] for r in part),
            "completion_tokens": sum(r["tokens"]["completion_tokens"] for r in part),
            "total_tokens": sum(r["tokens"]["total_tokens"] for r in part),
            "logical_calls": sum(r["tokens"]["logical_calls"] for r in part),
            "latency_ms_sum": sum(r["latency_ms"] for r in part),
            "tokens_mean": float(np.mean([r["tokens"]["total_tokens"] for r in part])) if part else 0,
            "latency_ms_mean": statistics.mean(r["latency_ms"] for r in part) if part else 0,
        }
    agents: dict[str, dict] = defaultdict(lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "latency_ms": 0.0})
    for r in rows.values():
        for name, values in r["by_agent"].items():
            for k, v in values.items():
                agents[name][k] += v
    dims: dict[str, list[float]] = defaultdict(list)
    for r in rows.values():
        for name, val in r["quality_dimensions"].items():
            dims[name].append(float(val))
    quality_dims = {name: mean_pct(vals) for name, vals in sorted(dims.items())}
    guard_status = Counter(str(e.get("status")) for r in rows.values() for e in r["guard_events"])
    return {
        "cases": len(rows), "execution_statuses": dict(Counter(r["execution_status"] for r in rows.values())),
        "terminal_statuses": dict(Counter(r["terminal_status"] for r in rows.values())),
        "strict_true": sum(r["strict_task_success"] is True for r in rows.values()),
        "strict_false": sum(r["strict_task_success"] is False for r in rows.values()),
        "business_true": sum(r["business_task_success"] is True for r in rows.values()),
        "business_false": sum(r["business_task_success"] is False for r in rows.values()),
        "fully_graded": sum(r["fully_graded"] for r in rows.values()),
        "assertion_failures": dict(Counter(c for r in rows.values() for c in r["assertion_failures"])),
        "tokens": totals,
        "provider_diagnostics": {
            "incomplete_turns": sum(r["provider_diagnostics_incomplete_turns"] for r in rows.values()),
            "cases_with_incomplete_turns": sorted(r["case_id"] for r in rows.values() if r["provider_diagnostics_incomplete_turns"]),
        },
        "tokens_per_case": mean_pct([r["tokens"]["total_tokens"] for r in rows.values()]),
        "prompt_tokens_per_case": mean_pct([r["tokens"]["prompt_tokens"] for r in rows.values()]),
        "completion_tokens_per_case": mean_pct([r["tokens"]["completion_tokens"] for r in rows.values()]),
        "latency_ms_per_case": mean_pct([r["latency_ms"] for r in rows.values()]),
        "latency_scope": "sum of recorded foreground LLM call latencies; not end-to-end HTTP wall time",
        "by_task_type": by_type, "by_agent": dict(sorted(agents.items())), "quality_dimensions": quality_dims,
        "dimension_mean_per_case": mean_pct([r["quality_dimension_mean"] for r in rows.values() if r["quality_dimension_mean"] is not None]),
        "guard": {
            "calls": sum(r["guard_calls"] for r in rows.values()),
            "truncated_calls": sum(r["guard_truncated_calls"] for r in rows.values()),
            "cases_with_truncation": sum(r["guard_truncated_calls"] > 0 for r in rows.values()),
            "status_counts": dict(guard_status),
            "reclaimed_chars_sum": sum(r["guard_reclaimed_chars"] for r in rows.values()),
            "raw_total_chars_sum": sum(r["guard_raw_total_chars"] for r in rows.values()),
            "kept_total_chars_sum": sum(r["guard_kept_total_chars"] for r in rows.values()),
        },
        "wardrobe": {
            "cases_with_summary_called": sum(r["summary_calls"] > 0 for r in rows.values()),
            "cases_with_summary_rendered": sum(r["summary_rendered"] for r in rows.values()),
            "rendered_chars_mean": statistics.mean([r["formatted_chars_max"] for r in rows.values() if r["summary_rendered"]]) if any(r["summary_rendered"] for r in rows.values()) else None,
            "rendered_chars_max": max([r["formatted_chars_max"] for r in rows.values()] or [0]),
        },
        "aggregate_grade": read_json(OUT / arm / "grades.json").get("aggregate"),
    }


def aggregate_judge(arm: str) -> dict[str, Any]:
    """Separate metered cost of the frozen Blind Judge for this arm."""
    report = read_json(OUT / arm / "judge.json")
    rows = [entry["judge"]["diagnostics"] for entry in report["results"]]
    return {
        "calls": len(rows),
        "prompt_tokens": sum(int(row["prompt_tokens"]) for row in rows),
        "completion_tokens": sum(int(row["completion_tokens"]) for row in rows),
        "total_tokens": sum(int(row["prompt_tokens"]) + int(row["completion_tokens"]) for row in rows),
        "latency_ms_sum": sum(float(row["latency_ms"]) for row in rows),
        "provider_attempts": sum(int(row.get("provider_attempts") or 0) for row in rows),
        "provider_retries": sum(int(row.get("retries") or 0) for row in rows),
        "degraded_responses": sum(bool(row.get("degraded_reason")) for row in rows),
        "models": sorted({str(row.get("model")) for row in rows}),
        "latency_scope": "recorded Judge provider/call latency; not end-to-end wall time",
    }


def paired(full_rows: dict[str, dict], compact_rows: dict[str, dict], ids: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {"n": len(ids), "outcomes": {}, "continuous": {}}
    for key in ("strict_task_success", "business_task_success"):
        both = only_full = only_compact = neither = null_count = 0
        for cid in ids:
            a, b = full_rows[cid][key], compact_rows[cid][key]
            if a is None or b is None:
                null_count += 1
            elif a and b: both += 1
            elif a: only_full += 1
            elif b: only_compact += 1
            else: neither += 1
        result["outcomes"][key] = {
            "both_true": both, "only_full_true": only_full, "only_compact_true": only_compact,
            "both_false": neither, "null_or_ungraded": null_count,
            "full_rate": (both + only_full) / max(1, len(ids) - null_count),
            "compact_rate": (both + only_compact) / max(1, len(ids) - null_count),
            "mcnemar_two_sided_exact_p": mcnemar_exact(only_full, only_compact),
        }
    for key in ("total_tokens", "prompt_tokens", "completion_tokens", "logical_calls"):
        a = [float(full_rows[c]["tokens"][key]) for c in ids]
        b = [float(compact_rows[c]["tokens"][key]) for c in ids]
        result["continuous"][key] = {
            "full_mean": statistics.mean(a), "compact_mean": statistics.mean(b),
            "full_median": statistics.median(a), "compact_median": statistics.median(b),
            "diff_compact_minus_full": bootstrap_diff_ci(a, b),
        }
    a = [full_rows[c]["latency_ms"] for c in ids]
    b = [compact_rows[c]["latency_ms"] for c in ids]
    result["continuous"]["latency_ms"] = {
        "full_mean": statistics.mean(a), "compact_mean": statistics.mean(b),
        "full_median": statistics.median(a), "compact_median": statistics.median(b),
        "diff_compact_minus_full": bootstrap_diff_ci(a, b),
    }
    vals_a = [full_rows[c]["quality_dimension_mean"] for c in ids if full_rows[c]["quality_dimension_mean"] is not None and compact_rows[c]["quality_dimension_mean"] is not None]
    vals_b = [compact_rows[c]["quality_dimension_mean"] for c in ids if full_rows[c]["quality_dimension_mean"] is not None and compact_rows[c]["quality_dimension_mean"] is not None]
    if vals_a:
        result["continuous"]["judge_dimension_mean"] = {
            "full_mean": statistics.mean(vals_a), "compact_mean": statistics.mean(vals_b),
            "diff_compact_minus_full": bootstrap_diff_ci(vals_a, vals_b),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-grade", action="store_true")
    args = parser.parse_args()
    manifest = read_json(MANIFEST)
    cases = {str(c["case_id"]): c for c in manifest["cases"]}
    if not args.skip_grade:
        for arm in ("full", "compact"):
            execution = read_json(OUT / arm / "execution.json")
            judge = read_json(OUT / arm / "judge.json")
            if execution.get("selected_case_count") != len(cases) or execution.get("completed_case_count") != len(cases):
                raise RuntimeError(f"{arm} execution incomplete: {execution.get('completed_case_count')} / {len(cases)}")
            graded = grade_report(execution, judge, manifest_path=MANIFEST, artifacts_path=ARTIFACTS)
            if graded.get("judge_status") != "complete" or not graded.get("full_oracle_grading_complete"):
                raise RuntimeError(f"{arm} grading incomplete: {graded.get('judge_status')} full={graded.get('full_oracle_grading_complete')}")
            write_json(OUT / arm / "grades.json", graded)
    grades = {arm: read_json(OUT / arm / "grades.json") for arm in ("full", "compact")}
    rows = {arm: collect_per_case_rows(arm, cases, grades[arm]["grades"]) for arm in ("full", "compact")}
    if set(rows["full"]) != set(cases) or set(rows["compact"]) != set(cases):
        raise RuntimeError(f"missing per-case data: {len(rows['full'])} / {len(cases)}")
    all_ids = sorted(cases)
    # Treatment is defined by the full arm actually rendering the legacy wardrobe
    # text. Some extension-only routes call the builder but never render it.
    affected = [cid for cid in all_ids if rows["full"][cid]["summary_rendered"]]
    unaffected = [cid for cid in all_ids if cid not in set(affected)]
    for arm in ("full", "compact"):
        write_json(OUT / arm / "per_case.json", rows[arm])
    summary = {
        "schema_version": "supplement.context_ab_report.v1",
        "status": "completed",
        "interpretation": "post-hoc paired diagnostic on the previously used 144 locked cases; not new unseen held-out evidence",
        "paired_design": {
            "manifest": str(MANIFEST.relative_to(ROOT)).replace("\\", "/"),
            "manifest_sha256": manifest.get("sha256"),
            "arms": {"full": "4524afc^ full wardrobe JSON", "compact": "current request-aware compact index"},
            "full_definition": "same API/product code at current commit; context only varies via in-process patch",
            "affected_definition": "full arm actually rendered the legacy wardrobe text at least once",
        },
    "arm_summaries": {arm: aggregate_arm(arm, rows[arm], grades[arm]["grades"]) for arm in ("full", "compact")},
        "all_cases": paired(rows["full"], rows["compact"], all_ids),
        "affected_cases": {
            "ids": affected, "by_task_type": dict(sorted(Counter(cases[c]["task_type"] for c in affected).items())),
            "paired": paired(rows["full"], rows["compact"], affected),
        },
        "unaffected_cases": {
            "ids": unaffected, "by_task_type": dict(sorted(Counter(cases[c]["task_type"] for c in unaffected).items())),
            "why": "extension-only routes use _format_extension_facts and do not render the compressed prompt index; they serve as a wiring/no-effect control",
            "paired": paired(rows["full"], rows["compact"], unaffected),
        },
    }
    for arm in ("full", "compact"):
        summary["arm_summaries"][arm]["judge_usage"] = aggregate_judge(arm)
    write_json(OUT / "summary.json", summary)
    print(json.dumps({
        "affected": len(affected), "unaffected": len(unaffected),
        "affected_types": summary["affected_cases"]["by_task_type"],
        "full": {k: summary["arm_summaries"]["full"][k] for k in ("strict_true", "business_true", "fully_graded", "tokens", "guard", "wardrobe")},
        "compact": {k: summary["arm_summaries"]["compact"][k] for k in ("strict_true", "business_true", "fully_graded", "tokens", "guard", "wardrobe")},
        "affected_paired": summary["affected_cases"]["paired"]["outcomes"],
        "affected_diff": {k: v["diff_compact_minus_full"] for k, v in summary["affected_cases"]["paired"]["continuous"].items()},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
