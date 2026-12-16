"""CLI for deterministic grading of an existing Benchmark v1 pilot report."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
for import_root in (ROOT, ROOT / "apps" / "api"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from evals.benchmark_v1._canonical import content_sha256  # noqa: E402
from evals.benchmark_v1.pilot.blind_judge import (  # noqa: E402
    benchmark_judge_protocol_metadata, blind_input_fingerprint, build_blind_judge_input, merge_judge_result,
)
from evals.benchmark_v1.pilot.oracle_grader import aggregate_grades, grade_execution  # noqa: E402
from evals.benchmark_v1.pilot.judge_evidence import project  # noqa: E402


ACTIVE_PILOT = ROOT / "evals" / "benchmark_v1" / "formal_natural_v2"
MANIFEST = ACTIVE_PILOT / "natural_pilot_manifest.json"
ARTIFACTS = ACTIVE_PILOT / "natural_pilot_artifacts.json"


def grade_report(
    report: dict[str, Any],
    judge_report: dict[str, Any] | None = None,
    *,
    manifest_path: Path = MANIFEST,
    artifacts_path: Path = ARTIFACTS,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = json.loads(artifacts_path.read_text(encoding="utf-8"))
    if report.get("manifest_sha256") != manifest.get("sha256"):
        raise ValueError("Execution report manifest SHA does not match the frozen pilot manifest")
    cases = {case["case_id"]: case for case in manifest["cases"]}
    rows = report.get("results") or []
    ids = [row["case_id"] for row in rows]
    if (not ids or len(set(ids)) != len(ids) or len(cases) != len(manifest["cases"])
            or report.get("selected_case_ids", ids) != ids
            or report.get("selected_case_count", len(ids)) != len(ids)):
        raise ValueError("Incomplete or duplicate execution selection")
    frozen = (report.get("preflight") or {}).get("artifacts_content_sha256")
    if frozen and frozen != content_sha256(artifacts):
        raise ValueError("Artifacts changed after execution")
    completed = {row["case_id"]: row for row in rows if row.get("execution_status") == "completed"}
    grades = []
    for execution in rows:
        case_id = str(execution.get("case_id") or "")
        if case_id not in cases:
            raise KeyError(f"Unknown pilot case in execution report: {case_id}")
        if execution.get("execution_status") == "error":
            grades.append(dict(case_id=case_id, task_type=cases[case_id]["task_type"],
                               execution_status="error", strict_task_success=False,
                               fully_graded=False, terminal_status="execution_error"))
            continue
        if case_id not in completed:
            raise ValueError(f"Invalid execution status for {case_id}")
        grade = grade_execution(cases[case_id], artifacts, execution)
        grade["terminal_status"] = execution["turns"][-1]["assistant_payload"]["status"]
        grades.append(grade)
    if judge_report is not None:
        if judge_report.get("source_report_sha256") != report.get("sha256"):
            raise ValueError("Judge report does not belong to the execution report")
        judge_ids = [row["case_id"] for row in judge_report.get("results") or []]
        if len(set(judge_ids)) != len(judge_ids) or set(judge_ids) - completed.keys():
            raise ValueError("Duplicate or unexpected judge case")
        by_case = {
            str(row.get("case_id") or ""): row.get("judge")
            for row in judge_report.get("results") or []
            if row.get("status") == "completed" and isinstance(row.get("judge"), dict)
        }
        protocol = benchmark_judge_protocol_metadata()
        for key, judged in by_case.items():
            packet = build_blind_judge_input(cases[key], artifacts, completed[key])
            packet = project(packet, (judge_report.get("protocol") or {}).get("evidence_profile"))
            if (judged.get("case_id") != key or judged.get("input_sha256") != blind_input_fingerprint(packet)
                    or any(judged.get(k) != protocol[k] for k in ("prompt_version", "prompt_sha256"))):
                raise ValueError(f"Judge protocol or input mismatch for {key}; rejudge this execution")
        grades = [
            merge_judge_result(
                grade,
                by_case[grade["case_id"]],
                case=cases[grade["case_id"]],
            )
            if grade["case_id"] in by_case else grade
            for grade in grades
        ]
    for grade in grades:
        execution = completed.get(grade["case_id"], {})
        grade["intermediate_failure_count"] = sum(
            (turn.get("assistant_payload") or {}).get("status") in {"failed", "http_error"}
            for turn in (execution.get("turns") or [])[:-1]
        )
        grade["simulation_incomplete"] = str(execution.get("termination_reason") or "").startswith("unanswered_field:")
        if grade["simulation_incomplete"]:
            grade["fully_graded"] = False
            grade["success_mode"] = None
            if grade.get("business_task_success") is True:
                grade["business_task_success"] = None
            if (grade.get("delivery") or {}).get("graceful_degradation_success") is True:
                grade["delivery"]["graceful_degradation_success"] = None
            if grade.get("strict_task_success") is True:
                grade["strict_task_success"] = None
    payload = {
        "schema_version": "styleforge.benchmark-v1.deterministic-grades.v1",
        "scoring_policy": "advisory_scores_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_report_sha256": report.get("sha256"),
        "manifest_sha256": manifest["sha256"],
        "full_oracle_grading_complete": bool(grades) and all(
            bool(row.get("fully_graded")) for row in grades
        ),
        "judge_status": (
            "complete" if judge_report is not None and len(grades) == sum(
                row.get("blind_judge") is not None for row in grades
            ) else ("partial" if judge_report is not None else "not_run")
        ),
        "grades": grades,
        "aggregate": aggregate_grades(grades),
    }
    payload["aggregate"].update(
        cases_with_intermediate_failures=sum(g["intermediate_failure_count"] > 0 for g in grades),
        incomplete_simulations=sum(g["simulation_incomplete"] for g in grades),
        execution_error_count=len(rows) - len(completed),
        manifest_case_count=len(cases),
        covers_full_manifest=set(ids) == set(cases),
        terminal_counts={status: sum(g["terminal_status"] == status for g in grades)
                         for status in sorted({g["terminal_status"] for g in grades})},
        strict_pass_with_completed_status=sum(
            g["terminal_status"] == "completed" and g["strict_task_success"] is True for g in grades
        ),
        formal_locked_test_eligible=False,
    )
    payload["sha256"] = content_sha256(payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--judge-report", type=Path)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    judge_report = (
        json.loads(args.judge_report.read_text(encoding="utf-8"))
        if args.judge_report else None
    )
    graded = grade_report(
        report,
        judge_report,
        manifest_path=args.manifest,
        artifacts_path=args.artifacts,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(graded, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(graded["aggregate"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
