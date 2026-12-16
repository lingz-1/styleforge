"""Merge disjoint planned reports, retaining legacy retry semantics for old reports."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.benchmark_v1._canonical import content_sha256  # noqa: E402


def merge_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    if not reports:
        raise ValueError("At least one execution report is required")
    manifest_hashes = {str(report.get("manifest_sha256") or "") for report in reports}
    if len(manifest_hashes) != 1 or not next(iter(manifest_hashes)):
        raise ValueError("Execution reports must share one non-empty manifest SHA")
    results_by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for report in reports:
        for field in ("vision_cache_sha256", "artifacts_content_sha256", "visual_evidence_version"):
            if (report.get("preflight") or {}).get(field) != (reports[0].get("preflight") or {}).get(field):
                raise ValueError(f"Cannot merge different {field} values")
        ids = [row["case_id"] for row in report.get("results") or []]
        if len(set(ids)) != len(ids) or report.get("selected_case_ids", ids) != ids or report.get("selected_case_count", len(ids)) != len(ids):
            raise ValueError("Incomplete or duplicate execution selection")
        if report.get("schema_version") != "styleforge.benchmark-v1.pilot-execution.v1":
            raise ValueError("Unsupported execution report schema")
        for result in report.get("results") or []:
            case_id = str(result.get("case_id") or "")
            if not case_id:
                raise ValueError("Execution result lacks case_id")
            if case_id not in results_by_id:
                order.append(case_id)
            elif report.get("selected_case_ids") is not None:
                raise ValueError(f"Duplicate case across execution reports: {case_id}")
            results_by_id[case_id] = dict(result)
    results = [results_by_id[case_id] for case_id in order]
    completed = [row for row in results if row.get("execution_status") == "completed"]
    payload = {
        "schema_version": "styleforge.benchmark-v1.pilot-execution.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "observational_pilot_not_formal_evidence",
        "manifest_sha256": next(iter(manifest_hashes)),
        "preflight": dict(reports[-1].get("preflight") or reports[0].get("preflight") or {}),
        "source_report_sha256s": [str(report.get("sha256") or "") for report in reports],
        "selected_case_count": len(results),
        "selected_case_ids": order,
        "completed_case_count": len(completed),
        "execution_error_count": len(results) - len(completed),
        "route_pass_count": sum(bool(row.get("route_pass")) for row in completed),
        "allowed_outcome_pass_count": sum(
            bool(row.get("allowed_outcome_pass")) for row in completed
        ),
        "tool_error_free_count": sum(
            bool(row.get("tool_error_free")) for row in completed
        ),
        "tool_execution_success_count": sum(
            bool(row.get("tool_execution_success", row.get("tool_error_free", True)))
            for row in completed
        ),
        "tool_recovery_case_count": sum(
            row.get("tool_recovery_success") is True for row in completed
        ),
        "unrecovered_tool_failure_count": sum(
            int(row.get("unrecovered_tool_failures") or 0) for row in completed
        ),
        "full_oracle_grading_complete": False,
        "results": results,
    }
    payload["sha256"] = content_sha256(payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.reports]
    merged = merge_reports(reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(merged, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "selected_case_count": merged["selected_case_count"],
        "completed_case_count": merged["completed_case_count"],
        "route_pass_count": merged["route_pass_count"],
        "allowed_outcome_pass_count": merged["allowed_outcome_pass_count"],
        "tool_error_free_count": merged["tool_error_free_count"],
        "tool_execution_success_count": merged["tool_execution_success_count"],
        "tool_recovery_case_count": merged["tool_recovery_case_count"],
        "unrecovered_tool_failure_count": merged["unrecovered_tool_failure_count"],
        "sha256": merged["sha256"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
