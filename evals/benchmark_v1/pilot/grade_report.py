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
from evals.benchmark_v1.pilot.blind_judge import merge_judge_result  # noqa: E402
from evals.benchmark_v1.pilot.oracle_grader import aggregate_grades, grade_execution  # noqa: E402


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
    grades = []
    for execution in report.get("results") or []:
        if execution.get("execution_status") != "completed":
            continue
        case_id = str(execution.get("case_id") or "")
        if case_id not in cases:
            raise KeyError(f"Unknown pilot case in execution report: {case_id}")
        grades.append(grade_execution(cases[case_id], artifacts, execution))
    if judge_report is not None:
        if judge_report.get("source_report_sha256") != report.get("sha256"):
            raise ValueError("Judge report does not belong to the execution report")
        by_case = {
            str(row.get("case_id") or ""): row.get("judge")
            for row in judge_report.get("results") or []
            if row.get("status") == "completed" and isinstance(row.get("judge"), dict)
        }
        grades = [
            merge_judge_result(
                grade,
                by_case[grade["case_id"]],
                case=cases[grade["case_id"]],
            )
            if grade["case_id"] in by_case else grade
            for grade in grades
        ]
    payload = {
        "schema_version": "styleforge.benchmark-v1.deterministic-grades.v1",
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
