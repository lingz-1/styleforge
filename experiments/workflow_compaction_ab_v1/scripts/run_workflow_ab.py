"""Paired actual-workflow A/B: no compaction vs the current production context path.

The frozen benchmark harness is restored from commit 5412b98 under
artifacts/evaluation/workflow_compaction_ab_v1/harness. The product code under
apps/api is the current checkout. Only this process's AgentRuntime/ContextGuard
methods are instrumented; no product source file is modified.

baseline: raw assembled bundle goes to the provider. Neither rolling summary,
          deterministic Guard fallback, nor the hard Guard rejection runs.
compression: unchanged current RollingContextCompactor + ContextGuard.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
RUN_ROOT = ROOT / "artifacts" / "evaluation" / "workflow_compaction_ab_v1"
HARNESS = RUN_ROOT / "harness"
for entry in (HARNESS, ROOT / "apps" / "api", ROOT):
    if str(entry) not in sys.path:
        sys.path.append(str(entry))

import evals as _evals_root  # noqa: E402

# Resolve benchmark modules from the frozen harness first. The harness package
# has no __init__.py, so extend the workspace package path instead of adding
# only its parent to sys.path (which would let the workspace copy win).
_HARNESS_EVALS = str(HARNESS / "evals")
if _HARNESS_EVALS not in _evals_root.__path__:
    _evals_root.__path__.insert(0, _HARNESS_EVALS)
from evals.benchmark_v1.pilot import run_pilot as frozen_pilot  # noqa: E402
from evals.benchmark_v1.pilot.api_runtime import ApiPilotExecutor  # noqa: E402
from evals.benchmark_v1.pilot.runtime import PilotConversationRunner  # noqa: E402
from styleforge.agentic.context import guard as guard_module  # noqa: E402
from styleforge.agentic.runtime.agent_runtime import AgentRuntime  # noqa: E402

MANIFEST = ROOT / "artifacts" / "evaluation" / "public582_v1" / "locked144_01" / "locked.json"
ARTIFACTS = ROOT / "artifacts" / "evaluation" / "public582_v1" / "locked144_01" / "locked_artifacts.json"
VISION = ROOT / "artifacts" / "evaluation" / "public" / "public_wardrobe_vision.json"

_EVENTS: list[dict[str, Any]] = []


def _bundle_chars(bundle: Any) -> tuple[int, int, int]:
    return (
        len(bundle.system_text) + len(bundle.model_user_message),
        len(bundle.runtime_context),
        len(bundle.model_user_message),
    )


def install_instrumentation(arm: str) -> None:
    """Patch this process only. The recorder keeps aggregate, non-secret sizes."""
    original_maybe = AgentRuntime._maybe_compact_context
    original_check = guard_module.ContextGuard.check

    if arm == "baseline":

        def bypass_compactor(
            self: AgentRuntime,
            agent: str,
            state: dict[str, Any],
            bundle: Any,
            guard: Any,
        ) -> Any:
            total, runtime, _ = _bundle_chars(bundle)
            budget = guard.runtime_budget(bundle)
            _EVENTS.append(
                {
                    "event": "compactor_bypass",
                    "agent": agent,
                    "raw_total_chars": total,
                    "raw_runtime_chars": runtime,
                    "runtime_budget": budget,
                    "would_trigger": budget <= 0 or runtime > budget,
                }
            )
            return bundle

        def bypass_guard(self: Any, bundle: Any) -> Any:
            total, runtime, _ = _bundle_chars(bundle)
            counterfactual = original_check(self, bundle)
            kept_total = 0
            if counterfactual.bundle is not None:
                kept_total = len(counterfactual.bundle.system_text) + len(
                    counterfactual.bundle.model_user_message
                )
            _EVENTS.append(
                {
                    "event": "guard_bypass",
                    "raw_total_chars": total,
                    "raw_runtime_chars": runtime,
                    "counterfactual_status": counterfactual.status,
                    "counterfactual_kept_total_chars": kept_total,
                    "counterfactual_reclaimed_chars": counterfactual.reclaimed_chars,
                    "delivered_total_chars": total,
                }
            )
            return guard_module.GuardResult(
                status=guard_module.CONTEXT_OK,
                warnings=["A/B baseline: full context delivered without compaction or truncation"],
                bundle=bundle,
            )

        AgentRuntime._maybe_compact_context = bypass_compactor  # type: ignore[method-assign]
        guard_module.ContextGuard.check = bypass_guard  # type: ignore[method-assign]
    else:
        from styleforge.agentic.context.rolling_compaction import RollingContextCompactor

        original_compact_if_needed = RollingContextCompactor.compact_if_needed

        def observed_rolling_compaction(
            compactor: Any,
            bundle: Any,
            **kwargs: Any,
        ) -> Any:
            compaction_outcome = original_compact_if_needed(compactor, bundle, **kwargs)
            _EVENTS.append(
                {
                    "event": "rolling_compaction_outcome",
                    "agent": kwargs.get("agent", ""),
                    "before_chars": int(compaction_outcome.before_chars),
                    "after_chars": int(compaction_outcome.after_chars),
                    "used_llm": bool(compaction_outcome.used_llm),
                    "summary_calls": int(compaction_outcome.summary_calls),
                    "fallback_reason": str(compaction_outcome.fallback_reason or ""),
                    "summarized_sections": len(compaction_outcome.summarized_sections),
                    "kept_recent_sections": len(compaction_outcome.kept_recent_sections),
                    "revision": int(compaction_outcome.revision),
                }
            )
            return compaction_outcome

        # AgentRuntime._maybe_compact_context returns only a PromptBundle, so its
        # return value cannot reveal whether the LLM summary succeeded. Observe
        # the actual compactor outcome separately instead of guessing from the
        # bundle or from model call counts.
        RollingContextCompactor.compact_if_needed = observed_rolling_compaction  # type: ignore[method-assign]

        def observed_compactor(
            self: AgentRuntime,
            agent: str,
            state: dict[str, Any],
            bundle: Any,
            guard: Any,
        ) -> Any:
            total, runtime, _ = _bundle_chars(bundle)
            budget = guard.runtime_budget(bundle)
            outcome = original_maybe(self, agent, state, bundle, guard)
            after = _bundle_chars(outcome)
            _EVENTS.append(
                {
                    "event": "compactor",
                    "agent": agent,
                    "raw_total_chars": total,
                    "raw_runtime_chars": runtime,
                    "runtime_budget": budget,
                    "would_trigger": budget <= 0 or runtime > budget,
                    "after_runtime_chars": after[1],
                    # Detailed outcome is in rolling_compaction_outcome events.
                    "after_runtime_is_fallback": bool(
                        after[1] < runtime and after[1] <= budget
                    ),
                }
            )
            return outcome

        def observed_guard(self: Any, bundle: Any) -> Any:
            before = _bundle_chars(bundle)
            result = original_check(self, bundle)
            after = _bundle_chars(result.bundle) if result.bundle is not None else (0, 0, 0)
            _EVENTS.append(
                {
                    "event": "guard",
                    "status": result.status,
                    "raw_total_chars": before[0],
                    "raw_runtime_chars": before[1],
                    "kept_total_chars": after[0],
                    "kept_runtime_chars": after[1],
                    "reclaimed_chars": result.reclaimed_chars,
                }
            )
            return result

        AgentRuntime._maybe_compact_context = observed_compactor  # type: ignore[method-assign]
        guard_module.ContextGuard.check = observed_guard  # type: ignore[method-assign]


def execute_case(
    arm: str,
    case: dict[str, Any],
    artifacts: dict[str, Any],
    visual: dict[str, Any] | None,
    readiness: dict[str, Any],
    manifest: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    case_id = str(case["case_id"])
    started = time.perf_counter()
    _EVENTS.clear()
    executor = ApiPilotExecutor(
        base_dsn=frozen_pilot.Settings.from_env().database_dsn,
        artifacts=artifacts,
        visual_attributes=visual,
    )
    try:
        observed = PilotConversationRunner().run(case, executor)
        final = observed.final_payload
        turn_routes = [str(turn.assistant_payload.get("task_type") or "") for turn in observed.turns]
        expected_route = str(case["task_type"])
        tool_metrics = frozen_pilot._tool_execution_metrics(observed.turns)
        transport_failed = any(
            turn.assistant_payload.get("status") == "http_error" for turn in observed.turns
        )
        if transport_failed:
            tool_metrics.update(
                tool_error_free=False,
                tool_execution_success=False,
                tool_recovery_success=False,
            )
        result: dict[str, Any] = {
            "case_id": case_id,
            "workflow_arm": arm,
            "execution_status": "error" if transport_failed else "completed",
            "transport_failed": transport_failed,
            "route_pass": bool(turn_routes) and all(route == expected_route for route in turn_routes),
            "initial_route_pass": bool(turn_routes) and turn_routes[0] == expected_route,
            "terminal_route_pass": bool(turn_routes) and turn_routes[-1] == expected_route,
            "turn_route_sequence": turn_routes,
            **tool_metrics,
            "allowed_outcome_pass": frozen_pilot.reasonable_terminal_outcome_allowed(case, final),
            "termination_reason": observed.termination_reason,
            "runtime_restarted": observed.runtime_restarted,
            "visual_items_seeded": executor.visual_items_seeded,
            "image_vectors_seeded": getattr(executor, "image_vectors_seeded", 0),
            "context_observations": getattr(executor, "context_observations", []),
            "visual_evidence": frozen_pilot.visual_evidence(case, artifacts, visual),
            "prior_business_history": executor.prior_business_history,
            "resume_mode": (
                "completed_result_replay" if final.get("selected_subgraph") == "completed_task_replay"
                else "session_restart"
            ) if observed.runtime_restarted else None,
            "restart_log": list(executor.restart_log),
            "state_observation": observed.state_observation,
            "turns": [asdict(turn) for turn in observed.turns],
            "compaction_events": list(_EVENTS),
        }
    except Exception as error:
        result = {
            "case_id": case_id,
            "workflow_arm": arm,
            "execution_status": "error",
            "error_type": type(error).__name__,
            "error": str(error)[:2000],
            "compaction_events": list(_EVENTS),
        }
    result["case_wall_seconds"] = round(time.perf_counter() - started, 3)
    report = frozen_pilot._report(manifest, readiness, [result], [case_id])
    destination = output_dir / "executions" / f"{case_id}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("baseline", "compression"), required=True)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--cases", nargs="*", default=[])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--output-root", type=Path, default=RUN_ROOT)
    args = parser.parse_args()
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("invalid shard")
    run_root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    artifacts = json.loads(args.artifacts.read_text(encoding="utf-8"))
    cases = [case for case in manifest["cases"] if not args.cases or case["case_id"] in set(args.cases)]
    if args.cases and len(cases) != len(set(args.cases)):
        raise SystemExit("unknown case id in --cases")
    cases = [
        case
        for index, case in enumerate(cases)
        if index % args.shard_count == args.shard_index
    ]
    readiness = frozen_pilot.preflight()
    if not all(readiness[key] for key in ("deepseek_configured", "database_configured", "database_ready")):
        raise RuntimeError(f"preflight failed: {readiness}")
    visual = frozen_pilot.load_visual_attribute_cache(VISION)
    from evals.benchmark_v1._canonical import content_sha256

    readiness["vision_cache_sha256"] = content_sha256(visual)
    readiness["visual_evidence_version"] = "visible_fields_v2"
    readiness["artifacts_content_sha256"] = content_sha256(artifacts)
    readiness["experiment"] = "workflow_compaction_ab_v1"
    readiness["workflow_arm"] = args.arm
    readiness["frozen_harness_commit"] = "5412b98"
    output_dir = run_root / args.arm
    install_instrumentation(args.arm)
    progress = {
        "arm": args.arm,
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "selected": [case["case_id"] for case in cases],
        "done": [],
    }
    progress_path = run_root / "status" / f"{args.arm}-shard{args.shard_index}.json"
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    for position, case in enumerate(cases, 1):
        case_id = str(case["case_id"])
        destination = output_dir / "executions" / f"{case_id}.json"
        cached = None
        if destination.exists() and not args.force:
            try:
                previous = json.loads(destination.read_text(encoding="utf-8"))
                row = previous["results"][0]
                if row.get("execution_status") == "completed" and row.get("workflow_arm") == args.arm:
                    cached = "skipped_completed"
            except Exception:
                cached = None
        if cached is None:
            row = execute_case(args.arm, case, artifacts, visual, readiness, manifest, output_dir)
            print(
                "CASE_DONE",
                args.arm,
                f"{position}/{len(cases)}",
                case_id,
                row["execution_status"],
                row.get("case_wall_seconds"),
                row.get("error_type", ""),
                flush=True,
            )
        else:
            row = {"case_id": case_id, "execution_status": "completed"}
            print("SKIP_DONE", args.arm, f"{position}/{len(cases)}", case_id, flush=True)
        progress["done"].append({"case_id": case_id, "execution_status": row["execution_status"]})
        progress["updated_at"] = datetime.now(timezone.utc).isoformat()
        temporary = progress_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(progress, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(progress_path)
    print("WORKER_DONE", args.arm, args.shard_index, len(cases), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
