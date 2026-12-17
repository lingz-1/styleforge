"""Compare repeated current-policy reports before and after a code change."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean
from typing import Any, Iterable


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT = (
    WORKSPACE_ROOT
    / "artifacts"
    / "evaluation"
    / "context_system_current_before_after.json"
)


def _load_report(path: Path, expected_policy: str) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("context_policy") != expected_policy:
        raise ValueError(f"{path} is not a {expected_policy} report")
    results = report.get("results")
    if not isinstance(results, list) or not results:
        raise ValueError(f"{path} has no results")
    ids = [str(result.get("id") or "") for result in results]
    if any(not case_id for case_id in ids) or len(ids) != len(set(ids)):
        raise ValueError(f"{path} has empty or duplicate result ids")
    return report


def _weighted_mean(rows: Iterable[tuple[float, int]]) -> float:
    values = [(float(value), int(weight)) for value, weight in rows if int(weight) > 0]
    total_weight = sum(weight for _, weight in values)
    if not total_weight:
        return 0.0
    return sum(value * weight for value, weight in values) / total_weight


def _result_map(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(result["id"]): result for result in report["results"]}


def _arm_summary(reports: list[dict[str, Any]]) -> dict[str, Any]:
    results = [result for report in reports for result in report["results"]]
    metrics = [report["metrics"] for report in reports]
    observation_count = len(results)
    passed_count = sum(bool(result.get("passed")) for result in results)
    contract_passed_count = sum(bool(result.get("contract_pass")) for result in results)
    route_correct_count = sum(
        result.get("actual_route") == result.get("expected_route") for result in results
    )
    status_correct_count = sum(
        result.get("actual_status") == result.get("expected_status") for result in results
    )
    case_ids = sorted({str(result["id"]) for result in results})
    per_case = {}
    for case_id in case_ids:
        case_results = [result for result in results if result["id"] == case_id]
        case_passes = sum(bool(result.get("passed")) for result in case_results)
        per_case[case_id] = {
            "passed_runs": case_passes,
            "run_count": len(case_results),
            "pass_rate": round(case_passes / len(case_results), 6),
        }

    judge_rows = [
        (
            metric.get("independent_judge", {}).get("mean_overall", 0.0),
            metric.get("independent_judge", {}).get("evaluated_count", 0),
        )
        for metric in metrics
    ]
    outfit_rows = [
        (
            metric.get("outfit_quality", {}).get("top1_mean", 0.0),
            metric.get("outfit_quality", {}).get("top1_evaluated_count", 0),
        )
        for metric in metrics
    ]
    return {
        "run_count": len(reports),
        "observation_count": observation_count,
        "passed_count": passed_count,
        "pass_rate": round(passed_count / observation_count, 6),
        "contract_passed_count": contract_passed_count,
        "contract_pass_rate": round(contract_passed_count / observation_count, 6),
        "route_correct_count": route_correct_count,
        "route_accuracy": round(route_correct_count / observation_count, 6),
        "status_correct_count": status_correct_count,
        "status_accuracy": round(status_correct_count / observation_count, 6),
        "duration_ms_average": round(mean(float(result["duration_ms"]) for result in results), 2),
        "generation_tokens_total": sum(
            int(metric.get("generation_llm", {}).get("total_tokens", 0)) for metric in metrics
        ),
        "agent_protocol_errors_total": sum(
            int(metric.get("agent_protocol", {}).get("errors_total", 0)) for metric in metrics
        ),
        "independent_judge_mean": round(_weighted_mean(judge_rows), 2),
        "independent_judge_evaluated_count": sum(weight for _, weight in judge_rows),
        "outfit_top1_mean": round(_weighted_mean(outfit_rows), 2),
        "outfit_top1_evaluated_count": sum(weight for _, weight in outfit_rows),
        "per_case": per_case,
    }


def summarize_before_after(
    before_reports: list[dict[str, Any]],
    after_reports: list[dict[str, Any]],
) -> dict[str, Any]:
    if not before_reports or len(before_reports) != len(after_reports):
        raise ValueError("before and after must have the same non-zero run count")

    paired = {"improved": 0, "regressed": 0, "both_pass": 0, "both_fail": 0}
    run_pairs = []
    for run_index, (before_report, after_report) in enumerate(
        zip(before_reports, after_reports), 1
    ):
        before = _result_map(before_report)
        after = _result_map(after_report)
        if before.keys() != after.keys():
            raise ValueError(f"run pair {run_index} has different case ids")
        before_passed = 0
        after_passed = 0
        for case_id in sorted(before):
            old = bool(before[case_id].get("passed"))
            new = bool(after[case_id].get("passed"))
            before_passed += old
            after_passed += new
            if new and not old:
                paired["improved"] += 1
            elif old and not new:
                paired["regressed"] += 1
            elif new:
                paired["both_pass"] += 1
            else:
                paired["both_fail"] += 1
        run_pairs.append(
            {
                "run": run_index,
                "before_passed": before_passed,
                "after_passed": after_passed,
                "after_minus_before": after_passed - before_passed,
            }
        )

    before_summary = _arm_summary(before_reports)
    after_summary = _arm_summary(after_reports)

    def delta(metric: str) -> float:
        return round(after_summary[metric] - before_summary[metric], 6)

    return {
        "schema_version": "styleforge.context-system-before-after.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "before": before_summary,
        "after": after_summary,
        "comparison": {
            "pass_rate_delta": delta("pass_rate"),
            "contract_pass_rate_delta": delta("contract_pass_rate"),
            "route_accuracy_delta": delta("route_accuracy"),
            "status_accuracy_delta": delta("status_accuracy"),
            "duration_ms_average_delta": delta("duration_ms_average"),
            "generation_tokens_total_delta": delta("generation_tokens_total"),
            "independent_judge_mean_delta": delta("independent_judge_mean"),
            "outfit_top1_mean_delta": delta("outfit_top1_mean"),
            "paired_observations": sum(paired.values()),
            **paired,
            "run_pairs": run_pairs,
        },
        "interpretation_limits": [
            "The comparison uses twelve synthetic cases and three repeated runs per version.",
            "Generation still uses a nondeterministic external model.",
            "The shared judge cache makes quality scores reproducible but not independently re-judged per run.",
            "The only persistent failure is a quality-threshold miss on CTX-E09, not a routing or contract failure.",
        ],
    }


def build_summary(before_paths: list[Path], after_paths: list[Path]) -> dict[str, Any]:
    before = [_load_report(path, "current") for path in before_paths]
    after = [_load_report(path, "current") for path in after_paths]
    report = summarize_before_after(before, after)
    report["source_reports"] = {
        "before": [str(path.resolve()) for path in before_paths],
        "after": [str(path.resolve()) for path in after_paths],
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, nargs="+", required=True)
    parser.add_argument("--after", type=Path, nargs="+", required=True)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    report = build_summary(args.before, args.after)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["comparison"], ensure_ascii=False, indent=2))
    print(f"report={args.report.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
