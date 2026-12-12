"""Blind semantic audit of frozen requests; never rewrite cases or score outfits."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
API_ROOT = WORKSPACE_ROOT / "apps/api"
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from evals.quality_benchmark import QualityBenchmarkCase, load_quality_cases  # noqa: E402
from evals.wardrobe_fixtures import fixture_item_id, load_fixture  # noqa: E402
from styleforge.common.console import configure_utf8_console  # noqa: E402
from styleforge.common.files import write_json_atomic  # noqa: E402
from styleforge.core.categories import infer_slot  # noqa: E402
from styleforge.core.config import Settings  # noqa: E402
from styleforge.llm.client import llm_client_from_settings, llm_request_deadline  # noqa: E402
from styleforge.orchestration.semantic_router import LlmTaskRouter  # noqa: E402


def compare_contract(
    case: QualityBenchmarkCase, parsed_route: str, extracted: dict[str, Any], *, anchor_slot: str = "",
) -> dict[str, Any]:
    """Flag differences for human adjudication, not as confirmed case errors."""
    explicit = set(extracted.get("required_slots") or [])
    grounded = explicit | ({anchor_slot} if anchor_slot else set())
    notes = []
    if parsed_route != case.expected_route:
        notes.append({"code": "route_difference", "expected": case.expected_route, "parsed": parsed_route})
    if case.expected_status == "completed" and case.expected_route in {"outfit_recommend", "item_advice"}:
        extra = sorted(set(case.required_slots) - grounded)
        if extra:
            notes.append({
                "code": "case_slots_not_explicitly_parsed", "slots": extra,
                "explanation": "May include legitimate implicit dressing structure; review original wording before changing anything.",
            })
        if not case.required_slot_alternatives:
            fixed = set(case.required_slots)
            if (({"top", "bottom"} <= fixed and not {"top", "bottom", "one_piece"} & grounded)
                    or ("one_piece" in fixed and "one_piece" not in grounded)):
                notes.append({"code": "fixed_core_without_explicit_selection",
                              "explanation": "The case selects one core structure while the parser found no explicit selection."})
        omitted = sorted(explicit - set(case.required_slots) - {slot for option in case.required_slot_alternatives for slot in option})
        if omitted:
            notes.append({"code": "parsed_requirement_not_in_case_contract", "slots": omitted})
    return {
        "id": case.case_id, "split": case.split, "request": case.request,
        "expected_route": case.expected_route, "parsed_route": parsed_route,
        "case_required_slots": list(case.required_slots),
        "case_required_slot_alternatives": [list(option) for option in case.required_slot_alternatives],
        "parsed_required_slots": sorted(explicit), "anchor_slot": anchor_slot,
        "semantic_extracted": extracted, "notes": notes,
        "status": "needs_review" if notes else "no_visible_difference",
    }


def audit_cases(cases, router, *, timeout_seconds: float = 10.0):
    rows, fixtures = [], {}
    for index, case in enumerate(cases, 1):
        anchor_slot = ""
        if case.anchor_item_key:
            if case.fixture not in fixtures:
                fixtures[case.fixture] = load_fixture(case.fixture)
            anchor_id = fixture_item_id(case.anchor_item_key)
            anchor = next((item for item in fixtures[case.fixture].items if item.item_id == anchor_id), None)
            anchor_slot = infer_slot(anchor.item_type) if anchor else ""
        try:
            # Only genuine request context is supplied. Expected routes,
            # benchmark slots, scores and IDs are never shown to the parser.
            with llm_request_deadline(timeout_seconds):
                outcome = router.route(
                    case.request, current_outfit_id=case.current_outfit_id,
                    has_current_items=bool(case.current_item_keys),
                    has_anchor_item=bool(case.anchor_item_key),
                    has_candidate_item=case.candidate_item is not None,
                    has_session_outfit=bool(case.pre_turns),
                    requested_task_type=case.requested_task_type or None,
                )
            row = compare_contract(case, outcome.route.task_type.value, dict(outcome.route.extracted), anchor_slot=anchor_slot)
            row["llm_usage"] = outcome.llm_usage
        except Exception as error:
            row = {"id": case.case_id, "split": case.split, "request": case.request, "status": "parse_failed",
                   "error_type": type(error).__name__, "llm_usage": getattr(error, "llm_usage", None) or {}}
        rows.append(row)
        print(f"[{index}/{len(cases)}] {case.case_id} {row['status']}", flush=True)
    return rows


def main() -> int:
    configure_utf8_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=WORKSPACE_ROOT / "evals/cases/system_quality_public_v4.json")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--mode", choices=["configured"], required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=10.0)
    args = parser.parse_args()
    report_path = args.report.resolve()
    report_path.relative_to(WORKSPACE_ROOT)
    frozen_hash = hashlib.sha256(args.cases.read_bytes()).hexdigest()
    cases = load_quality_cases(args.cases)
    if args.case:
        known = {case.case_id for case in cases}
        if set(args.case) - known:
            raise ValueError("Unknown selected case IDs")
        cases = tuple(case for case in cases if case.case_id in args.case)
    llm = llm_client_from_settings(Settings.from_env())
    if llm is None:
        raise ValueError("Configured semantic audit requires an LLM client")
    rows = audit_cases(cases, LlmTaskRouter(llm), timeout_seconds=args.timeout_seconds)
    counts = Counter(row["status"] for row in rows)
    usage = [row["llm_usage"] for row in rows]
    report = {
        "audit_protocol": "blind_semantic_contract_audit_v1", "generated_at": datetime.now(timezone.utc).isoformat(),
        "cases_path": str(args.cases.resolve()), "cases_sha256": frozen_hash,
        "unchanged_during_run": hashlib.sha256(args.cases.read_bytes()).hexdigest() == frozen_hash,
        "case_count": len(rows), "status_counts": dict(counts),
        "note_counts": dict(Counter(note["code"] for row in rows for note in row.get("notes", []))),
        "scope": "protocol_audit_only_not_outfit_generation_or_holdout_quality_evaluation",
        "requires_human_adjudication": True,
        "llm_usage": {key: sum(int(entry.get(key) or 0) for entry in usage)
                      for key in ("logical_calls", "provider_attempts", "provider_retries", "total_tokens")},
        "results": rows,
    }
    write_json_atomic(report_path, report)
    print(f"Audit summary: {dict(counts)}; report: {report_path}", flush=True)
    return 1 if counts["parse_failed"] or not report["unchanged_during_run"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
