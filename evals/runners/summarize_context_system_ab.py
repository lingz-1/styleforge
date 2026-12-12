"""Aggregate repeated context-system A/B reports without rerunning the LLM."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean
from typing import Any, Iterable


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT = WORKSPACE_ROOT / "artifacts" / "evaluation" / "context_system_ab_summary.json"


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


def summarize_reports(
    legacy_reports: list[dict[str, Any]], current_reports: list[dict[str, Any]]
) -> dict[str, Any]:
    if not legacy_reports or len(legacy_reports) != len(current_reports):
        raise ValueError("legacy and current must have the same non-zero run count")

    paired = {"current_wins": 0, "legacy_wins": 0, "both_pass": 0, "both_fail": 0}
    run_pairs = []
    for run_index, (legacy_report, current_report) in enumerate(
        zip(legacy_reports, current_reports), 1
    ):
        legacy = _result_map(legacy_report)
        current = _result_map(current_report)
        if legacy.keys() != current.keys():
            raise ValueError(f"run pair {run_index} has different case ids")
        legacy_passes = 0
        current_passes = 0
        for case_id in sorted(legacy):
            legacy_passed = bool(legacy[case_id].get("passed"))
            current_passed = bool(current[case_id].get("passed"))
            legacy_passes += legacy_passed
            current_passes += current_passed
            if current_passed and not legacy_passed:
                paired["current_wins"] += 1
            elif legacy_passed and not current_passed:
                paired["legacy_wins"] += 1
            elif current_passed:
                paired["both_pass"] += 1
            else:
                paired["both_fail"] += 1
        run_pairs.append(
            {
                "run": run_index,
                "legacy_passed": legacy_passes,
                "current_passed": current_passes,
                "current_minus_legacy": current_passes - legacy_passes,
            }
        )

    legacy_summary = _arm_summary(legacy_reports)
    current_summary = _arm_summary(current_reports)
    return {
        "schema_version": "styleforge.context-system-ab-summary.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "legacy": legacy_summary,
        "current": current_summary,
        "comparison": {
            "pass_rate_delta": round(
                current_summary["pass_rate"] - legacy_summary["pass_rate"], 6
            ),
            "contract_pass_rate_delta": round(
                current_summary["contract_pass_rate"]
                - legacy_summary["contract_pass_rate"],
                6,
            ),
            "route_accuracy_delta": round(
                current_summary["route_accuracy"] - legacy_summary["route_accuracy"], 6
            ),
            "status_accuracy_delta": round(
                current_summary["status_accuracy"] - legacy_summary["status_accuracy"], 6
            ),
            "paired_observations": sum(paired.values()),
            **paired,
            "run_pairs": run_pairs,
        },
        "interpretation_limits": [
            "Only three repeated runs and twelve synthetic cases were evaluated per arm.",
            "The configured pipeline and DeepSeek generation are nondeterministic.",
            "Routing and agent-protocol failures remain mixed into end-to-end pass rates.",
            "Judge scores reuse a shared cache and are descriptive, not an independent blind trial.",
        ],
    }


def build_summary(legacy_paths: list[Path], current_paths: list[Path]) -> dict[str, Any]:
    legacy = [_load_report(path, "legacy") for path in legacy_paths]
    current = [_load_report(path, "current") for path in current_paths]
    report = summarize_reports(legacy, current)
    report["source_reports"] = {
        "legacy": [str(path.resolve()) for path in legacy_paths],
        "current": [str(path.resolve()) for path in current_paths],
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", type=Path, nargs="+", required=True)
    parser.add_argument("--current", type=Path, nargs="+", required=True)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    report = build_summary(args.legacy, args.current)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["comparison"], ensure_ascii=False, indent=2))
    print(f"report={args.report.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
