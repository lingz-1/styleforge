"""Run a deep, offline audit of the formal StyleForge Benchmark v1 dataset."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[3]
for import_root in (ROOT, ROOT / "apps" / "api"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from evals.benchmark_v1._canonical import content_sha256  # noqa: E402


HERE = Path(__file__).resolve().parent
SPECS = HERE.parent / "specs"
REPORT = ROOT / "artifacts/evaluation/formal/validation_audit.json"

FILES = {
    "manifest": HERE / "formal_manifest.json",
    "artifacts": HERE / "formal_artifacts.json",
    "blueprints": HERE / "formal_blueprints.json",
    "dataset_audit": HERE / "dataset_audit.json",
    "fixture_capacity": HERE / "fixture_capacity_audit.json",
    "calibration": HERE / "human_calibration_36.json",
    "second_rater": HERE / "second_rater_overlap_18.json",
}

SUPPORTED_CODE_ASSERTIONS = {
    "returns_three_candidates",
    "uses_owned_items",
    "uses_unowned_item",
    "preserves_anchor_item",
    "preserves_anchor_in_all_candidates",
    "drops_anchor_item",
    "preserves_non_target_items",
    "uses_owned_replacement",
    "changes_locked_item",
    "preserves_locked_dress_and_shoes",
    "changes_dress",
    "changes_shoes",
    "changes_confirmed_top",
    "changes_confirmed_bottom",
    "keeps_candidate_non_persistent",
    "persists_candidate_to_wardrobe",
    "adds_candidate_to_wardrobe",
    "reports_existing_category_as_absent",
}


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _hash_valid(payload: Mapping[str, Any]) -> bool:
    expected = payload.get("sha256")
    body = {key: value for key, value in payload.items() if key != "sha256"}
    return expected == content_sha256(body)


def audit() -> dict[str, Any]:
    from evals.benchmark_v1.formal.build_formal import build

    # Audit the checked-in inputs against freshly computed capacity and review data.
    generated = build()
    data = {
        name: _load(path) if name in {"manifest", "artifacts", "blueprints"}
        else json.loads(generated[path])
        for name, path in FILES.items()
    }
    manifest = data["manifest"]
    artifacts = data["artifacts"]
    cases = list(manifest.get("cases") or ())
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []

    def check(name: str, condition: bool, details: Any, *, warning: bool = False) -> None:
        row = {"name": name, "status": "pass" if condition else ("warning" if warning else "fail"), "details": details}
        checks.append(row)
        if not condition:
            (warnings if warning else errors).append(row)

    for name, payload in data.items():
        check(f"{name}_content_hash", _hash_valid(payload), {"sha256": payload.get("sha256")})

    taxonomy = _load(SPECS / "task_taxonomy.json")
    interactions = _load(SPECS / "interaction_matrix.json")
    splits = _load(SPECS / "split_protocol.json")
    expected_tasks = {name: int(value["case_count"]) for name, value in taxonomy["tasks"].items()}
    expected_splits = {name: int(value["case_count"]) for name, value in splits["splits"].items()}
    actual_tasks = Counter(str(case.get("task_type")) for case in cases)
    actual_interactions = Counter(str(case.get("interaction_type")) for case in cases)
    actual_complexity = Counter(str(case.get("complexity")) for case in cases)
    actual_splits = Counter(str(case.get("split")) for case in cases)
    check("case_count", len(cases) == 240, {"actual": len(cases), "expected": 240})
    check("task_distribution", dict(actual_tasks) == expected_tasks, {"actual": dict(actual_tasks), "expected": expected_tasks})
    check("interaction_distribution", dict(actual_interactions) == interactions["interaction_types"], {"actual": dict(actual_interactions), "expected": interactions["interaction_types"]})
    check("complexity_distribution", dict(actual_complexity) == taxonomy["complexity_distribution"], {"actual": dict(actual_complexity), "expected": taxonomy["complexity_distribution"]})
    check("split_distribution", dict(actual_splits) == expected_splits, {"actual": dict(actual_splits), "expected": expected_splits})

    case_ids = [str(case.get("case_id") or "") for case in cases]
    messages = ["".join(str((case.get("conversation") or {}).get("initial_user_message") or "").split()) for case in cases]
    check("unique_case_ids", len(set(case_ids)) == len(case_ids), {"unique": len(set(case_ids)), "total": len(case_ids)})
    check("unique_initial_requests", len(set(messages)) == len(messages), {"unique": len(set(messages)), "total": len(messages)})

    family_splits: dict[str, set[str]] = defaultdict(set)
    for case in cases:
        family_splits[str(case.get("scenario_family_id") or "")].add(str(case.get("split") or ""))
    leaks = {family: sorted(values) for family, values in family_splits.items() if len(values) > 1}
    check("scenario_family_split_isolation", not leaks, {"leaks": leaks})

    snapshots = {str(row.get("snapshot_id") or ""): row for row in artifacts.get("closet_snapshots") or ()}
    evidence = {str(row.get("evidence_bundle_id") or ""): row for row in artifacts.get("evidence_bundles") or ()}
    states = {(str(row.get("fixture_id") or ""), str(row.get("sha256") or "")) for row in artifacts.get("state_fixtures") or ()}
    missing_artifacts = []
    contract_issues = []
    oracle_issues = []
    interaction_issues = []
    for case in cases:
        case_id = str(case.get("case_id") or "")
        environment = case.get("environment") or {}
        snapshot_id = str(environment.get("closet_snapshot_id") or "")
        evidence_id = str(environment.get("evidence_bundle_id") or "")
        state_key = (str(environment.get("initial_state_fixture_id") or ""), str(environment.get("initial_state_fixture_sha256") or ""))
        if snapshot_id not in snapshots or evidence_id not in evidence or state_key not in states:
            missing_artifacts.append(case_id)

        task = str(case.get("task_type") or "")
        execution = case.get("execution_input") or {}
        output = case.get("output_contract") or {}
        if task == "outfit_recommend" and output.get("required_candidate_count") != 3:
            contract_issues.append(f"{case_id}: recommend count")
        if task == "outfit_modify" and (not execution.get("current_item_keys") or not execution.get("target_slot")):
            contract_issues.append(f"{case_id}: modify input")
        if task == "item_advice" and not execution.get("anchor_item_key"):
            contract_issues.append(f"{case_id}: anchor")
        if task == "wardrobe_compatibility" and not execution.get("candidate_fact_reference"):
            contract_issues.append(f"{case_id}: candidate")
        if task == "style_advice" and not (case.get("oracle") or {}).get("style_grounding"):
            contract_issues.append(f"{case_id}: style grounding")

        assertions = []
        for kind in ("must", "must_not"):
            assertions.extend((case.get("oracle") or {}).get(kind) or ())
        codes = [str(row.get("code") or "") for row in assertions]
        if len(set(codes)) != len(codes):
            oracle_issues.append(f"{case_id}: duplicate assertion code")
        for assertion in assertions:
            grader = str(assertion.get("grader") or "")
            code = str(assertion.get("code") or "")
            if grader not in {"code", "hybrid"}:
                oracle_issues.append(f"{case_id}: invalid grader {grader}")
            if grader == "code" and code not in SUPPORTED_CODE_ASSERTIONS:
                oracle_issues.append(f"{case_id}: unsupported code assertion {code}")

        interaction = str(case.get("interaction_type") or "")
        conversation = case.get("conversation") or {}
        simulator = case.get("user_simulator") or {}
        if interaction == "business_resume" and (not conversation.get("resume_user_message") or not conversation.get("interrupt_after_semantic_checkpoint")):
            interaction_issues.append(f"{case_id}: incomplete resume contract")
        if interaction == "multi_turn" and (not (case.get("scenario") or {}).get("hidden_intent") or not simulator.get("state_transition_rules")):
            interaction_issues.append(f"{case_id}: incomplete disclosure contract")
        if interaction == "edge_case":
            allowed = set((case.get("oracle") or {}).get("allowed_outcomes") or ())
            edge_codes = set(codes)
            if "completed" in allowed or "detects_constraint_conflict" not in edge_codes:
                interaction_issues.append(f"{case_id}: weak edge contract")

    check("artifact_referential_integrity", not missing_artifacts, {"missing_case_ids": missing_artifacts})
    check("task_execution_contracts", not contract_issues, {"issues": contract_issues})
    check("oracle_grader_compatibility", not oracle_issues, {"issues": oracle_issues})
    check("interaction_state_contracts", not interaction_issues, {"issues": interaction_issues})

    capacity = data["fixture_capacity"]
    check("fixture_candidate_capacity", int(capacity.get("insufficient_case_count") or 0) == 0, {"insufficient_case_ids": capacity.get("insufficient_case_ids") or []})

    calibration = list(data["calibration"].get("entries") or ())
    overlap = list(data["second_rater"].get("entries") or ())
    calibration_ids = {str(row.get("case_id") or "") for row in calibration}
    overlap_ids = {str(row.get("case_id") or "") for row in overlap}
    calibration_tasks = Counter(str(row.get("task_type") or "") for row in calibration)
    calibration_splits = Counter(str(row.get("source_split") or "") for row in calibration)
    check("calibration_primary_selection", len(calibration) == 36 and calibration_tasks == Counter({task: 6 for task in expected_tasks}) and calibration_splits == Counter({"development": 18, "calibration_selection": 18}), {"case_count": len(calibration), "task_counts": dict(calibration_tasks), "split_counts": dict(calibration_splits)})
    check("calibration_locked_test_exclusion", all(row.get("source_split") != "locked_test" for row in calibration), {})
    check("second_rater_overlap", len(overlap) == 18 and overlap_ids <= calibration_ids and Counter(str(row.get("task_type") or "") for row in overlap) == Counter({task: 3 for task in expected_tasks}), {"case_count": len(overlap)})
    pending_outputs = sum(row.get("system_output") is None for row in calibration)
    check("calibration_outputs_pending", pending_outputs == 0, {"pending": pending_outputs, "required": len(calibration)}, warning=True)

    similarity = data["dataset_audit"].get("lexical_similarity_review") or {}
    review_pairs = sum(int(value.get("pairs_at_or_above_threshold") or 0) for value in similarity.values())
    check("high_similarity_manual_review", review_pairs == 0, {"flagged_pairs": review_pairs, "policy": "review_trigger_not_auto_delete"}, warning=True)
    review_counts = Counter(str(case.get("review_status") or "") for case in cases)
    check("human_case_review", review_counts.get("human_approved", 0) == 240, {"review_status_counts": dict(review_counts)}, warning=True)

    runner_sources = [
        (HERE.parent / "pilot" / name).read_text(encoding="utf-8")
        for name in ("run_pilot.py", "run_blind_judge.py", "grade_report.py")
    ]
    check("formal_runner_path_support", all("--manifest" in source and "--artifacts" in source for source in runner_sources), {})

    report: dict[str, Any] = {
        "schema_version": "styleforge.benchmark-v1.formal-validation-audit.v1",
        "status": "failed" if errors else ("program_validated_with_human_gates" if warnings else "ready"),
        "case_count": len(cases),
        "error_count": len(errors),
        "warning_count": len(warnings),
        "checks": checks,
        "blocking_errors": errors,
        "human_gate_warnings": warnings,
        "formal_locked_test_ready": not errors and not warnings,
    }
    report["sha256"] = content_sha256(report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=REPORT)
    parser.add_argument("--fail-on-error", action="store_true")
    args = parser.parse_args()
    report = audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "case_count": report["case_count"],
        "error_count": report["error_count"],
        "warning_count": report["warning_count"],
        "formal_locked_test_ready": report["formal_locked_test_ready"],
        "output": str(args.output),
    }, ensure_ascii=False, indent=2))
    return 1 if args.fail_on_error and report["error_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
