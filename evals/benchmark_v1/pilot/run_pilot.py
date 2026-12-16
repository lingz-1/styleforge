"""Preflight or execute the active 36-case quality pilot against the current API."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
for import_root in (ROOT, ROOT / "apps" / "api"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from evals.benchmark_v1._canonical import content_sha256  # noqa: E402
from evals.p_outfit_vision import load_visual_attribute_cache  # noqa: E402
from evals.benchmark_v1.pilot.api_runtime import ApiPilotExecutor  # noqa: E402
from evals.benchmark_v1.pilot.runtime import PilotConversationRunner  # noqa: E402
from evals.benchmark_v1.pilot.oracle_grader import (  # noqa: E402
    _closet_items,
    reasonable_terminal_outcome_allowed,
)
from styleforge.core.config import Settings  # noqa: E402
from styleforge.services.catalog_attributes import VISIBLE_FIELDS  # noqa: E402
from styleforge.repositories.database import connect  # noqa: E402


ACTIVE_PILOT = ROOT / "evals" / "benchmark_v1" / "formal_natural_v2"
MANIFEST = ACTIVE_PILOT / "natural_pilot_manifest.json"
ARTIFACTS = ACTIVE_PILOT / "natural_pilot_artifacts.json"
DEFAULT_REPORT = ROOT / "artifacts" / "evaluation" / "benchmark_v1_natural36_execution.json"


def _tool_execution_metrics(turns: Any) -> dict[str, Any]:
    failed = 0
    recovered = 0
    unrecovered = 0
    for turn in turns:
        payload = getattr(turn, "assistant_payload", None)
        if not isinstance(payload, dict):
            payload = (turn or {}).get("assistant_payload") if isinstance(turn, dict) else {}
        agent_tools = ((payload or {}).get("diagnostics") or {}).get("agent_tools") or {}
        workflow_recovered = bool(
            ((payload or {}).get("agentic_outcome") or {}).get(
                "batch_tool_failures_recovered"
            )
        )
        trace = agent_tools.get("trace") or []
        rows = trace if isinstance(trace, list) else [trace]
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or row.get("status") != "error":
                continue
            failed += 1
            tool = str(row.get("tool") or "")
            repaired = any(
                isinstance(later, dict)
                and later.get("status") == "ok"
                and str(later.get("tool") or "") == tool
                for later in rows[index + 1:]
            ) or workflow_recovered
            if repaired:
                recovered += 1
            else:
                unrecovered += 1
    return {
        "failed_tool_calls": failed,
        "recovered_tool_calls": recovered,
        "unrecovered_tool_failures": unrecovered,
        "tool_error_free": failed == 0,
        "tool_execution_success": unrecovered == 0,
        "tool_recovery_success": True if failed and unrecovered == 0 else None,
    }


def preflight() -> dict[str, Any]:
    settings = Settings.from_env()
    database_ready = False
    database_error = ""
    if settings.database_dsn:
        try:
            connection = connect(settings.database_dsn)
            try:
                connection.execute("SELECT 1").fetchone()
                database_ready = True
            finally:
                connection.close()
        except Exception as error:
            database_error = f"{type(error).__name__}: {error}"
    return {
        "deepseek_configured": bool(settings.deepseek_api_key),
        "database_configured": bool(settings.database_dsn),
        "database_ready": database_ready,
        "database_error": database_error,
        "runtime": "current_bounded_multi_agent_api_isolated_schema",
        "dynamic_user_simulator": True,
        "durable_business_restart": True,
        "architecture_internal_checkpoint_injection": False,
        "formal_evidence_eligible": False,
    }


def visual_evidence(case, artifacts, visual):
    """Project only the seeded closet's visible attributes, without provider metadata."""
    if not visual:
        return {}
    result = {}
    for item in _closet_items(case, artifacts):
        if item.get("source") != "polyvore":
            continue
        attrs = visual[str(item["dataset_item_id"])]["attributes"]
        facts = {k: attrs[k] for k in ("colors", "primary_color", "features", "description",
                 *VISIBLE_FIELDS, "style", "material") if attrs.get(k)}
        result[item["item_id"]] = facts
    return result


def execute(
    case_ids: list[str],
    *,
    output: Path,
    manifest_path: Path = MANIFEST,
    artifacts_path: Path = ARTIFACTS,
    vision_cache: Path | None = None,
) -> dict[str, Any]:
    settings = Settings.from_env()
    readiness = preflight()
    if not all(
        readiness[key]
        for key in ("deepseek_configured", "database_configured", "database_ready")
    ):
        raise RuntimeError(f"Pilot execution preflight failed: {readiness}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = json.loads(artifacts_path.read_text(encoding="utf-8"))
    cases_by_id = {case["case_id"]: case for case in manifest["cases"]}
    selected = case_ids or list(cases_by_id)
    if not selected or len(selected) != len(set(selected)) or len(cases_by_id) != len(manifest["cases"]):
        raise ValueError("Empty or duplicate case IDs in selection or manifest")
    visual = load_visual_attribute_cache(vision_cache) if vision_cache else None
    readiness["vision_cache_sha256"] = content_sha256(visual) if visual is not None else None
    readiness["visual_evidence_version"] = "visible_fields_v2" if visual is not None else None
    readiness["artifacts_content_sha256"] = content_sha256(artifacts)
    unknown = sorted(set(selected) - set(cases_by_id))
    if unknown:
        raise KeyError(f"Unknown pilot case ids: {unknown}")
    results = []
    runner = PilotConversationRunner()
    for case_id in selected:
        case = cases_by_id[case_id]
        executor = ApiPilotExecutor(
            base_dsn=settings.database_dsn,
            artifacts=artifacts,
            visual_attributes=visual,
        )
        try:
            observed = runner.run(case, executor)
            final = observed.final_payload
            turn_routes = [
                str(turn.assistant_payload.get("task_type") or "")
                for turn in observed.turns
            ]
            expected_route = str(case["task_type"])
            tool_metrics = _tool_execution_metrics(observed.turns)
            transport_failed = any(
                turn.assistant_payload.get("status") == "http_error"
                for turn in observed.turns
            )
            if transport_failed:
                tool_metrics.update(
                    tool_error_free=False,
                    tool_execution_success=False,
                    tool_recovery_success=False,
                )
            result = {
                "case_id": case_id,
                "execution_status": "error" if transport_failed else "completed",
                "transport_failed": transport_failed,
                "route_pass": bool(turn_routes) and all(
                    route == expected_route for route in turn_routes
                ),
                "initial_route_pass": bool(turn_routes)
                and turn_routes[0] == expected_route,
                "terminal_route_pass": bool(turn_routes)
                and turn_routes[-1] == expected_route,
                "turn_route_sequence": turn_routes,
                **tool_metrics,
                "allowed_outcome_pass": reasonable_terminal_outcome_allowed(
                    case, final,
                ),
                "termination_reason": observed.termination_reason,
                "runtime_restarted": observed.runtime_restarted,
                "visual_items_seeded": executor.visual_items_seeded,
                "image_vectors_seeded": getattr(executor, "image_vectors_seeded", 0),
                "context_observations": getattr(executor, "context_observations", []),
                "visual_evidence": visual_evidence(case, artifacts, visual),
                "prior_business_history": executor.prior_business_history,
                "resume_mode": (
                    "completed_result_replay" if final.get("selected_subgraph") == "completed_task_replay"
                    else "session_restart"
                ) if observed.runtime_restarted else None,
                "restart_log": list(executor.restart_log),
                "state_observation": observed.state_observation,
                "turns": [asdict(turn) for turn in observed.turns],
            }
        except Exception as error:
            result = {
                "case_id": case_id,
                "execution_status": "error",
                "error_type": type(error).__name__,
                "error": str(error),
            }
        results.append(result)
        partial = _report(manifest, readiness, results, selected)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(partial, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return partial


def _report(
    manifest: dict[str, Any],
    readiness: dict[str, Any],
    results: list[dict[str, Any]],
    selected: list[str] | None = None,
) -> dict[str, Any]:
    completed = [item for item in results if item["execution_status"] == "completed"]
    payload = {
        "schema_version": "styleforge.benchmark-v1.pilot-execution.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "observational_pilot_not_formal_evidence",
        "manifest_sha256": manifest["sha256"],
        "preflight": readiness,
        "selected_case_ids": selected or [row["case_id"] for row in results],
        "selected_case_count": len(selected or results),
        "completed_case_count": len(completed),
        "execution_error_count": sum(
            item.get("execution_status") == "error" for item in results
        ),
        "route_pass_count": sum(bool(item.get("route_pass")) for item in completed),
        "allowed_outcome_pass_count": sum(
            bool(item.get("allowed_outcome_pass")) for item in completed
        ),
        "tool_error_free_count": sum(
            bool(item.get("tool_error_free")) for item in completed
        ),
        "tool_execution_success_count": sum(
            bool(item.get("tool_execution_success")) for item in completed
        ),
        "tool_recovery_case_count": sum(
            item.get("tool_recovery_success") is True for item in completed
        ),
        "unrecovered_tool_failure_count": sum(
            int(item.get("unrecovered_tool_failures") or 0) for item in completed
        ),
        "full_oracle_grading_complete": False,
        "results": results,
    }
    payload["sha256"] = content_sha256(payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--case", action="append", dest="case_ids", default=[])
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--vision-cache", type=Path)
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(preflight(), ensure_ascii=False, indent=2))
        return 0
    report = execute(
        args.case_ids,
        output=args.output,
        manifest_path=args.manifest,
        artifacts_path=args.artifacts,
        vision_cache=args.vision_cache,
    )
    print(json.dumps({
        "output": str(args.output),
        "selected_case_count": report["selected_case_count"],
        "completed_case_count": report["completed_case_count"],
        "route_pass_count": report["route_pass_count"],
        "allowed_outcome_pass_count": report["allowed_outcome_pass_count"],
        "tool_error_free_count": report["tool_error_free_count"],
        "tool_execution_success_count": report["tool_execution_success_count"],
        "tool_recovery_case_count": report["tool_recovery_case_count"],
        "unrecovered_tool_failure_count": report["unrecovered_tool_failure_count"],
        "sha256": report["sha256"],
    }, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
