"""Run the pilot-frozen blind Judge over an existing execution report."""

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
from evals.benchmark_v1.pilot.judge_evidence import project  # noqa: E402
from evals.benchmark_v1.pilot.blind_judge import (  # noqa: E402
    benchmark_judge_protocol_metadata,
    blind_input_fingerprint,
    build_blind_judge_input,
    judge_case,
)
from styleforge.core.config import Settings  # noqa: E402
from styleforge.llm.client import llm_client_from_settings  # noqa: E402


ACTIVE_PILOT = ROOT / "evals" / "benchmark_v1" / "formal_natural_v2"
MANIFEST = ACTIVE_PILOT / "natural_pilot_manifest.json"
ARTIFACTS = ACTIVE_PILOT / "natural_pilot_artifacts.json"


def execute(
    report: dict[str, Any],
    *,
    output: Path,
    manifest_path: Path = MANIFEST,
    artifacts_path: Path = ARTIFACTS,
    existing_results: list[dict[str, Any]] | None = None,
    evidence_profile: str | None = None,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = json.loads(artifacts_path.read_text(encoding="utf-8"))
    if report.get("manifest_sha256") != manifest.get("sha256"):
        raise ValueError("Execution report manifest SHA does not match the frozen pilot manifest")
    llm = llm_client_from_settings(Settings.from_env())
    if llm is None:
        raise RuntimeError("Blind Judge execution requires DEEPSEEK_API_KEY")
    cases = {case["case_id"]: case for case in manifest["cases"]}
    completed_by_case = {
        str(row.get("case_id") or ""): row
        for row in existing_results or []
        if row.get("status") == "completed"
    }
    results = []
    for execution in report.get("results") or []:
        if execution.get("execution_status") != "completed":
            continue
        case_id = str(execution.get("case_id") or "")
        cached = (completed_by_case.get(case_id) or {}).get("judge") or {}
        protocol = benchmark_judge_protocol_metadata()
        if (cached.get("prompt_version") == protocol["prompt_version"]
                and cached.get("prompt_sha256") == protocol["prompt_sha256"]
                and cached.get("input_sha256") == blind_input_fingerprint(
                    project(build_blind_judge_input(cases[case_id], artifacts, execution), evidence_profile))):
            results.append(completed_by_case[case_id])
            continue
        try:
            judged = judge_case(
                llm,
                case=cases[case_id],
                artifacts=artifacts,
                execution=execution,
                **({"evidence_profile": evidence_profile} if evidence_profile else {}),
            )
            results.append({"case_id": case_id, "status": "completed", "judge": judged})
        except Exception as error:
            results.append({
                "case_id": case_id,
                "status": "error",
                "error_type": type(error).__name__,
                "error": str(error),
            })
        partial = _report(report, manifest, results, evidence_profile)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(partial, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    final = _report(report, manifest, results, evidence_profile)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(final, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return final


def _report(
    source: MappingLike,
    manifest: MappingLike,
    results: list[dict[str, Any]],
    evidence_profile: str | None = None,
) -> dict[str, Any]:
    payload = {
        "schema_version": "styleforge.benchmark-v1.blind-judge-report.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_report_sha256": source.get("sha256"),
        "manifest_sha256": manifest.get("sha256"),
        "protocol": benchmark_judge_protocol_metadata(),
        "completed_case_count": sum(row.get("status") == "completed" for row in results),
        "error_case_count": sum(row.get("status") == "error" for row in results),
        "results": results,
    }
    if evidence_profile:
        payload["protocol"]["evidence_profile"] = evidence_profile
    payload["sha256"] = content_sha256(payload)
    return payload


MappingLike = dict[str, Any]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path, nargs="?")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(benchmark_judge_protocol_metadata(), ensure_ascii=False, indent=2))
        return 0
    if args.report is None or args.output is None:
        parser.error("--execute requires report and --output")
    report = json.loads(args.report.read_text(encoding="utf-8"))
    existing_results = None
    if args.resume:
        if not args.output.exists():
            parser.error("--resume requires an existing --output report")
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        if previous.get("source_report_sha256") != report.get("sha256"):
            raise ValueError("Resume report source SHA does not match the execution report")
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        if previous.get("manifest_sha256") != manifest.get("sha256"):
            raise ValueError("Resume report manifest SHA does not match the selected manifest")
        existing_results = list(previous.get("results") or [])
    judged = execute(
        report,
        output=args.output,
        manifest_path=args.manifest,
        artifacts_path=args.artifacts,
        existing_results=existing_results,
    )
    print(json.dumps({
        "completed_case_count": judged["completed_case_count"],
        "error_case_count": judged["error_case_count"],
        "formal_locked_test_eligible": judged["protocol"]["formal_locked_test_eligible"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
