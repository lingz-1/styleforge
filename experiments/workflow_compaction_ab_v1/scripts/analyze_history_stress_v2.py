"""Merge, blind-judge and analyze the v2 real-workflow compaction A/B.

The cases are a post-hoc synthetic long-history stress set, not fresh natural
cases and not part of the frozen locked benchmark.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
HARNESS = ROOT / "artifacts" / "evaluation" / "workflow_compaction_ab_v1" / "harness"
for _path in (str(HARNESS), str(ROOT / "apps" / "api"), str(ROOT)):
    if _path not in sys.path:
        sys.path.append(_path)

import evals as _evals_root  # noqa: E402

# Use the complete frozen benchmark copies, while allowing their unchanged
# imports of helper modules such as evals.p_outfit_vision from the workspace.
_HARNESS_EVALS = str(HARNESS / "evals")
if _HARNESS_EVALS not in _evals_root.__path__:
    _evals_root.__path__.insert(0, _HARNESS_EVALS)
from evals.benchmark_v1.pilot import grade_report, run_blind_judge, run_pilot  # noqa: E402
from evals.benchmark_v1.pilot.judge_evidence import PROFILE  # noqa: E402


OUTROOT = ROOT / "artifacts" / "evaluation" / "workflow_compaction_ab_v1" / "history_stress_v2"
MANIFEST = OUTROOT / "manifest.json"
ARTIFACTS = OUTROOT / "artifacts.json"
ARMS = ("baseline", "compression")
SEED = 20261219
BOOTSTRAP_N = 20000
BINARY_METRICS = ("business", "strict", "quality", "joint", "response_presence", "allowed_outcome")


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def merge_arm(arm: str) -> Path:
    manifest = _load(MANIFEST)
    ids = [case["case_id"] for case in manifest["cases"]]
    rows: dict[str, dict[str, Any]] = {}
    readiness = None
    for path in sorted((OUTROOT / arm / "executions").glob("*.json")):
        envelope = _load(path)
        if envelope.get("manifest_sha256") != manifest["sha256"]:
            raise ValueError(f"{path}: manifest hash mismatch")
        if len(envelope.get("results") or []) != 1:
            raise ValueError(f"{path}: expected one selected result")
        result = envelope["results"][0]
        case_id = str(result.get("case_id") or "")
        if case_id in rows:
            raise ValueError(f"duplicate case {case_id}")
        if result.get("execution_status") != "completed":
            raise ValueError(f"{case_id}: {result.get('execution_status')}")
        if readiness is None:
            readiness = envelope["preflight"]
        elif envelope["preflight"] != readiness:
            raise ValueError(f"{case_id}: preflight changed within arm")
        rows[case_id] = result
    missing = [case_id for case_id in ids if case_id not in rows]
    if missing or len(rows) != len(ids):
        raise ValueError(f"{arm}: expected {len(ids)} completed cases, missing={missing}")
    merged = run_pilot._report(
        manifest,
        readiness,
        [rows[case_id] for case_id in ids],
        ids,
    )
    destination = OUTROOT / arm / "merged_execution.json"
    _write(destination, merged)
    print("MERGED", arm, len(ids), merged["sha256"])
    return destination


def judge_arm(arm: str) -> Path:
    report_path = OUTROOT / arm / "merged_execution.json"
    if not report_path.exists():
        raise FileNotFoundError("run merge first")
    report = _load(report_path)
    output = OUTROOT / arm / "judge.json"
    existing: list[dict[str, Any]] = []
    if output.exists():
        old = _load(output)
        if old.get("source_report_sha256") == report["sha256"]:
            existing = list(old.get("results") or [])
    completed_before = sum(row.get("status") == "completed" for row in existing)
    print("JUDGE_START", arm, "cached", completed_before, flush=True)
    final = run_blind_judge.execute(
        report,
        output=output,
        manifest_path=MANIFEST,
        artifacts_path=ARTIFACTS,
        existing_results=existing,
        evidence_profile=PROFILE,
    )
    print("JUDGE_DONE", arm, final["completed_case_count"], final["error_case_count"], flush=True)
    return output


def _rate(values: list[bool | None]) -> dict[str, Any]:
    known = [value for value in values if value is not None]
    hits = sum(value is True for value in known)
    n = len(known)
    z = 1.959963984540054
    if not n:
        return {"success": 0, "known": 0, "unknown": len(values), "rate": None,
                "wilson_low": None, "wilson_high": None}
    p = hits / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return {
        "success": hits, "known": n, "unknown": len(values) - n, "rate": p,
        "wilson_low": max(0.0, center - half), "wilson_high": min(1.0, center + half),
    }


def _mcnemar_exact(baseline_only: int, compression_only: int) -> float:
    n = baseline_only + compression_only
    if not n:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(baseline_only, compression_only) + 1))
    return min(1.0, 2 * tail / (2 ** n))


def _bootstrap_ci(differences: list[float], *, seed: int) -> list[float]:
    if not differences:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(differences)
    means = sorted(sum(differences[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(BOOTSTRAP_N))
    return [means[int(0.025 * (BOOTSTRAP_N - 1))], means[int(0.975 * (BOOTSTRAP_N - 1))]]


def _paired_binary(base: list[bool | None], comp: list[bool | None], index: int) -> dict[str, Any]:
    both_true = base_only = comp_only = both_false = unknown = 0
    for b, c in zip(base, comp, strict=True):
        if b is None or c is None:
            unknown += 1
        elif b and c:
            both_true += 1
        elif b and not c:
            base_only += 1
        elif not b and c:
            comp_only += 1
        else:
            both_false += 1
    known = both_true + base_only + comp_only + both_false
    differences = [int(c is True) - int(b is True) for b, c in zip(base, comp, strict=True)
                   if b is not None and c is not None]
    return {
        "paired_known": known, "paired_unknown": unknown,
        "both_success": both_true, "baseline_only_success": base_only,
        "compression_only_success": comp_only, "both_failure": both_false,
        "difference_pp": 100 * sum(differences) / known if known else None,
        "paired_bootstrap_95_ci_pp": [100 * x for x in _bootstrap_ci(differences, seed=SEED + index)],
        "mcnemar_exact_two_sided_p": _mcnemar_exact(base_only, comp_only) if known else None,
    }


def _usage(execution: dict[str, Any]) -> dict[str, Any]:
    total = {key: 0 for key in ("logical_calls", "provider_attempts", "provider_retries",
                                "prompt_tokens", "completion_tokens", "total_tokens", "latency_ms")}
    agents: dict[str, int] = {}
    incomplete_turns = 0
    status_counts: dict[str, int] = {}
    for turn in execution.get("turns") or []:
        assistant = turn.get("assistant_payload") or {}
        status = str(assistant.get("status") or "")
        status_counts[status] = status_counts.get(status, 0) + 1
        foreground = (assistant.get("llm_usage") or {}).get("foreground") or {}
        for key in total:
            total[key] += int(foreground.get(key) or 0)
        if foreground and foreground.get("provider_diagnostics_complete") is False:
            incomplete_turns += 1
        for agent, value in (foreground.get("by_agent") or {}).items():
            agents[agent] = agents.get(agent, 0) + int(value or 0)
    total["turns"] = len(execution.get("turns") or [])
    total["incomplete_turns"] = incomplete_turns
    total["turn_status_counts"] = status_counts
    total["agent_logical_calls"] = agents
    total["wall_seconds"] = float(execution.get("case_wall_seconds") or 0)
    return total


def analyze() -> None:
    manifest = _load(MANIFEST)
    ids = [case["case_id"] for case in manifest["cases"]]
    grades: dict[str, dict[str, Any]] = {}
    executions_raw: dict[str, dict[str, dict[str, Any]]] = {}
    case_rows: list[dict[str, Any]] = []
    binary_values: dict[str, dict[str, list[bool | None]]] = {arm: {} for arm in ARMS}
    continuous: dict[str, dict[str, list[float]]] = {arm: {} for arm in ARMS}
    cost_pair_diffs: dict[str, list[float]] = {}

    for arm in ARMS:
        report = _load(OUTROOT / arm / "merged_execution.json")
        judge = _load(OUTROOT / arm / "judge.json")
        if judge["source_report_sha256"] != report["sha256"]:
            raise ValueError(f"{arm}: judge is not for this merged report")
        if judge["completed_case_count"] != len(ids) or judge["error_case_count"] != 0:
            raise ValueError(f"{arm}: judge incomplete")
        graded = grade_report.grade_report(report, judge, manifest_path=MANIFEST, artifacts_path=ARTIFACTS)
        if graded.get("judge_status") != "complete" or len(graded["grades"]) != len(ids):
            raise ValueError(f"{arm}: grading incomplete")
        grades[arm] = graded
        _write(OUTROOT / arm / "grades.json", graded)
        executions_raw[arm] = {row["case_id"]: row for row in report["results"]}
        for entry in graded["grades"]:
            case_id = entry["case_id"]
            quality_dims = entry.get("blind_judge", {}).get("dimension_scores") or {}
            q = entry.get("task_quality") or {}
            quality = bool(q.get("task_dimension_pass")) if quality_dims else None
            strict = entry.get("strict_task_success")
            business = entry.get("business_task_success", entry.get("business_response_success"))
            joint = (strict is True and quality is True) if strict is not None and quality is not None else None
            row = {
                "case_id": case_id, "task_type": entry.get("task_type"),
                "terminal_status": entry.get("terminal_status"), "success_mode": entry.get("success_mode"),
                "business": business, "strict": strict, "quality": quality, "joint": joint,
                "response_presence": entry.get("response_presence_success"),
                "allowed_outcome": entry.get("allowed_outcome_pass"),
                "route_pass": entry.get("route_pass"),
                "tool_execution_success": entry.get("tool_execution_success"),
                "hard_violation_observed": entry.get("hard_violation_observed"),
                "fully_graded": entry.get("fully_graded"),
                "failures": [a["code"] for a in entry.get("assertions", []) if a.get("status") == "fail"],
                "dimension_scores": quality_dims,
                "quality_pending": q.get("pending") or [],
                "mean_at_3": q.get("mean_at_3"),
            }
            case_rows.append({"arm": arm, **row})
            for key in BINARY_METRICS:
                binary_values[arm].setdefault(key, []).append(row[key])
            usage = _usage(executions_raw[arm][case_id])
            for key in ("prompt_tokens", "completion_tokens", "total_tokens", "logical_calls",
                        "latency_ms", "wall_seconds", "turns"):
                continuous[arm].setdefault(key, []).append(float(usage[key]))
            compactor_tokens = 0
            for turn in executions_raw[arm][case_id].get("turns", []):
                for call in (((turn.get("assistant_payload") or {}).get("llm_usage") or {})
                             .get("foreground") or {}).get("call_timings") or []:
                    if call.get("agent") == "context_compactor":
                        # call_timings has provider token counts but no combined field.
                        compactor_tokens += int(call.get("prompt_tokens") or 0)
                        compactor_tokens += int(call.get("completion_tokens") or 0)
            continuous[arm].setdefault("context_compactor_tokens", []).append(float(compactor_tokens))

    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "logical_calls",
                "latency_ms", "wall_seconds", "turns", "context_compactor_tokens"):
        cost_pair_diffs[key] = [c - b for b, c in zip(continuous["baseline"][key],
                                                      continuous["compression"][key], strict=True)]

    # Ensure every paired comparison includes all cases, even if a grader emits None.
    for key in BINARY_METRICS:
        assert len(binary_values["baseline"][key]) == len(ids) == len(binary_values["compression"][key])

    summary: dict[str, Any] = {
        "protocol": "posthoc_synthetic_long_history_stress_v2_not_formal_or_unseen",
        "manifest_sha256": manifest["sha256"], "case_count": len(ids),
        "evidence_profile": PROFILE, "bootstrap_replicates": BOOTSTRAP_N, "seed": SEED,
        "arms": {},
        "paired_binary": {key: _paired_binary(binary_values["baseline"][key],
                                               binary_values["compression"][key], i)
                          for i, key in enumerate(BINARY_METRICS)},
        "cost_and_usage": {},
        "events": {},
    }
    for arm in ARMS:
        aggregate = grades[arm]["aggregate"]
        summary["arms"][arm] = {
            "grades_sha256": grades[arm]["sha256"],
            "judge_status": grades[arm]["judge_status"],
            "fully_graded_case_count": sum(row["fully_graded"] is True for row in grades[arm]["grades"]),
            "rates": {key: _rate(binary_values[arm][key]) for key in BINARY_METRICS},
            "hard_violation_count": sum(row["hard_violation_observed"] is True for row in grades[arm]["grades"]),
            "terminal_counts": aggregate.get("terminal_counts"),
            "success_mode_counts": {
                mode: sum(row.get("success_mode") == mode for row in grades[arm]["grades"])
                for mode in sorted({str(row.get("success_mode")) for row in grades[arm]["grades"]})
            },
            "by_task": {},
        }
        for task in sorted({row["task_type"] for row in grades[arm]["grades"]}):
            rows = [row for row in case_rows if row["arm"] == arm and row["task_type"] == task]
            summary["arms"][arm]["by_task"][task] = {
                "n": len(rows),
                "counts": {key: sum(row[key] is True for row in rows) for key in ("business", "strict", "quality", "joint")},
                "unknown": {key: sum(row[key] is None for row in rows) for key in ("business", "strict", "quality", "joint")},
            }
        summary["cost_and_usage"][arm] = {
            key: {"total": sum(values), "mean": statistics.mean(values),
                  "median": statistics.median(values),
                  "min": min(values), "max": max(values)}
            for key, values in continuous[arm].items()
        }
        summary["cost_and_usage"][arm]["foreground_incomplete_turns"] = sum(
            _usage(row)["incomplete_turns"] for row in executions_raw[arm].values()
        )
        summary["cost_and_usage"][arm]["turn_status_counts"] = {}
        for row in executions_raw[arm].values():
            for status, count in _usage(row)["turn_status_counts"].items():
                bucket = summary["cost_and_usage"][arm]["turn_status_counts"]
                bucket[status] = bucket.get(status, 0) + count
        event_counts: dict[str, int] = {}
        rolling: list[dict[str, Any]] = []
        guard_status: dict[str, int] = {}
        guard_cases: set[str] = set()
        for case_id, row in executions_raw[arm].items():
            for event in row.get("compaction_events") or []:
                name = str(event.get("event") or "")
                event_counts[name] = event_counts.get(name, 0) + 1
                if name == "rolling_compaction_outcome":
                    rolling.append({"case_id": case_id, **event})
                if name in {"guard", "guard_bypass"}:
                    status = str(event.get("status") or name)
                    guard_status[status] = guard_status.get(status, 0) + 1
                    if status == "over_budget" or int(event.get("counterfactual_reclaimed_chars") or 0) > 0:
                        guard_cases.add(case_id)
        summary["events"][arm] = {
            "event_counts": event_counts, "guard_status": guard_status,
            "guard_cases_with_over_budget_or_counterfactual_reclaim": sorted(guard_cases),
            "rolling_outcomes": rolling,
            "rolling_used_llm_true": sum(e.get("used_llm") is True for e in rolling),
            "rolling_used_llm_false": sum(e.get("used_llm") is False for e in rolling),
            "rolling_success_cases": sorted({e["case_id"] for e in rolling if e.get("used_llm") is True}),
            "rolling_fallback_reasons": {
                reason: sum(e.get("fallback_reason") == reason for e in rolling)
                for reason in sorted({str(e.get("fallback_reason") or "") for e in rolling})
                if reason
            },
        }

    baseline_cost = summary["cost_and_usage"]["baseline"]
    compression_cost = summary["cost_and_usage"]["compression"]
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "logical_calls",
                "latency_ms", "wall_seconds"):
        differences = cost_pair_diffs[key]
        base_mean = baseline_cost[key]["mean"]
        comp_mean = compression_cost[key]["mean"]
        summary["cost_and_usage"].setdefault("paired_differences", {})[key] = {
            "compression_minus_baseline_mean": comp_mean - base_mean,
            "paired_bootstrap_95_ci": _bootstrap_ci(differences, seed=SEED + 100),
            "total_ratio_compression_over_baseline": (
                compression_cost[key]["total"] / baseline_cost[key]["total"]
                if baseline_cost[key]["total"] else None
            ),
            "pairs_compression_lower": sum(value < 0 for value in differences),
            "pairs_equal": sum(value == 0 for value in differences),
            "pairs_compression_higher": sum(value > 0 for value in differences),
        }
    summary["judge_usage"] = {}
    for arm in ARMS:
        judge = _load(OUTROOT / arm / "judge.json")
        diagnostics = [row["judge"]["diagnostics"] for row in judge["results"]]
        summary["judge_usage"][arm] = {
            "model": sorted({str(d.get("model")) for d in diagnostics}),
            "calls": len(diagnostics),
            "prompt_tokens": sum(int(d.get("prompt_tokens") or 0) for d in diagnostics),
            "completion_tokens": sum(int(d.get("completion_tokens") or 0) for d in diagnostics),
            "latency_ms": sum(float(d.get("latency_ms") or 0) for d in diagnostics),
            "retries": sum(int(d.get("retries") or 0) for d in diagnostics),
        }
    summary["case_table"] = case_rows
    _write(OUTROOT / "summary.json", summary)
    _write(OUTROOT / "case_table.json", case_rows)
    with (OUTROOT / "case_table.csv").open("w", encoding="utf-8", newline="") as handle:
        columns = [
            "arm", "case_id", "task_type", "terminal_status", "success_mode",
            "business", "strict", "quality", "joint", "response_presence",
            "allowed_outcome", "route_pass", "tool_execution_success",
            "hard_violation_observed", "fully_graded", "failures",
        ]
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in case_rows:
            writer.writerow({**row, "failures": ";".join(row["failures"])})
    # Compact human-readable result for the terminal and for the report author.
    print(json.dumps({
        "protocol": summary["protocol"], "n": len(ids),
        "rates": {arm: {key: {k: v for k, v in summary["arms"][arm]["rates"][key].items()
                              if k in {"success", "known", "unknown", "rate", "wilson_low", "wilson_high"}}
                         for key in BINARY_METRICS} for arm in ARMS},
        "paired_binary": summary["paired_binary"],
        "cost_and_usage": summary["cost_and_usage"], "events": summary["events"],
        "judge_usage": summary["judge_usage"],
    }, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("merge", "judge", "analyze", "all"))
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if args.stage == "merge":
        for arm in ([args.arm] if args.arm else ARMS):
            merge_arm(arm)
    elif args.stage == "judge":
        for arm in ([args.arm] if args.arm else ARMS):
            judge_arm(arm)
    elif args.stage == "analyze":
        analyze()
    else:
        for arm in ARMS:
            merge_arm(arm)
        for arm in ARMS:
            judge_arm(arm)
        analyze()


if __name__ == "__main__":
    main()
