"""Read-only sensitivity analysis of saved evaluations, not a new benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean
from typing import Any

from evals.analysis.global_validation import distribution, outfit_scores, rate


ROOT = Path(__file__).resolve().parents[2]
PROFILES = {"basic_usefulness_65": 65.0, "good_quality_70": 70.0}


def _finite_score(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 100


def _contract_ok(row: dict[str, Any]) -> bool:
    return (row.get("contract_pass") is True
            and row.get("actual_route") == row.get("expected_route")
            and row.get("actual_status") == row.get("expected_status"))


def analyze_report(report: dict[str, Any]) -> dict[str, Any]:
    """Keep every failure and missing score in the planned denominators."""
    if report.get("contract_protocol") != "per_outfit_v2":
        raise ValueError("Acceptance profiles require the per_outfit_v2 saved protocol")
    rows = report.get("results") or []
    ids = [row["id"] for row in rows]
    if not rows or len(ids) != len(set(ids)) or report.get("case_count") != len(rows):
        raise ValueError("Report must contain each evaluated case exactly once")
    outfit_rows = [row for row in rows
                   if row.get("expected_route") in {"outfit_recommend", "item_advice"}
                   and row.get("expected_status") == "completed" and row.get("quality_eligible")]
    scores_by_case = {row["id"]: {rank: score for rank, score in outfit_scores(row).items()
                                 if _finite_score(score)} for row in outfit_rows}
    observed = [score for values in scores_by_case.values() for score in values.values()]
    top1 = [values[1] for values in scores_by_case.values() if 1 in values]
    complete = [values for values in scores_by_case.values() if set(values) == {1, 2, 3}]

    def rank_pass(row, rank, threshold):
        validity = (row.get("outfit_quality") or {}).get("hard_valid_at_3") or []
        score = scores_by_case[row["id"]].get(rank)
        return (row.get("actual_route") == row.get("expected_route")
                and row.get("actual_status") == "completed"
                and len(validity) >= rank and validity[rank - 1] is True
                and score is not None and score >= threshold)

    profiles = {}
    for name, threshold in PROFILES.items():
        case_results = []
        for row in rows:
            judge = row.get("independent_judge") or {}
            score = judge.get("overall")
            # Only the numeric quality threshold changes; missing judges,
            # route/status errors and every non-quality issue remain failures.
            remaining = sorted(set(row.get("issue_categories") or []) - {"independent_judge_below_minimum"})
            passed = _contract_ok(row) and not remaining and _finite_score(score) and score >= threshold
            case_results.append({"id": row["id"], "accepted": passed, "original_passed": bool(row.get("passed")),
                                 "score": score if _finite_score(score) else None,
                                 "remaining_issues": remaining})
        rank_results = {row["id"]: [rank_pass(row, rank, threshold) for rank in (1, 2, 3)]
                        for row in outfit_rows}
        profiles[name] = {
            "threshold": threshold,
            "retrospective_case_acceptance_not_outfit_quality": rate(
                sum(row["accepted"] for row in case_results), len(rows)),
            "outfit_quality": {
                "top1_pass_including_missing": rate(sum(values[0] for values in rank_results.values()), len(outfit_rows)),
                "any_of_3_pass_including_missing": rate(sum(any(values) for values in rank_results.values()), len(outfit_rows)),
                "all_3_pass_including_missing": rate(sum(all(values) for values in rank_results.values()), len(outfit_rows)),
                "individual_pass_at_planned_3": rate(sum(sum(values) for values in rank_results.values()), 3 * len(outfit_rows)),
                "individual_pass_at_observed": rate(sum(sum(values) for values in rank_results.values()), len(observed)),
            },
            "cases": case_results, "per_rank_pass": rank_results,
        }
    completed = [row for row in rows if row.get("actual_status") == "completed"]
    latency = [float(row["duration_ms"]) for row in completed if _finite_score_time(row.get("duration_ms"))]
    return {
        "analysis_protocol": "retrospective_acceptance_profiles_v1",
        "scope": "saved_run_sensitivity_not_new_generation_or_preregistered_benchmark",
        "source_variant": report.get("variant"), "case_count": len(rows),
        "original_pass": rate(sum(bool(row.get("passed")) for row in rows), len(rows)),
        "original_contract_pass": rate(sum(_contract_ok(row) for row in rows), len(rows)),
        "profiles": profiles,
        "unchanged_quality_scores": {
            "top1": distribution(top1), "mean_at_3": distribution([fmean(values.values()) for values in complete]),
            "individual": distribution(observed), "eligible_outfit_cases": len(outfit_rows),
            "top1_coverage": rate(len(top1), len(outfit_rows)),
            "three_score_coverage": rate(len(complete), len(outfit_rows)),
            "observed_outfits_at_planned_3": rate(len(observed), 3 * len(outfit_rows)),
        },
        "generation_efficiency": {
            "completed_latency_ms": distribution(latency),
            "within_5s_among_completed": rate(sum(value <= 5000 for value in latency), len(completed)),
            "within_5s_among_all_requests": rate(sum(row.get("actual_status") == "completed"
                and _finite_score_time(row.get("duration_ms")) and row["duration_ms"] <= 5000 for row in rows), len(rows)),
            "foreground_logical_calls": distribution([int(row.get("llm_call_count") or 0) for row in rows]),
        },
        "interpretation": [
            "Thresholds were chosen after inspecting an existing run with user authorization; this is exploratory.",
            "65 means basic usefulness, 70 remains the good-quality comparator; neither changes any score.",
            "Task-level item_advice scores are not per-outfit quality. Report these separately.",
            "Every planned outfit, parse failure and missing judge remains in the strict denominator.",
            "Hard constraints and unverified product performance are not waived by lowering scores.",
            "Any contractual mismatch with the original request needs independent adjudication, not automatic removal.",
            "A higher acceptance rate under a lower threshold is not model improvement or a literature benchmark comparison.",
        ],
    }


def _finite_score_time(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < float("inf")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    source, target = args.source.resolve(), args.report.resolve()
    if not source.is_relative_to(ROOT) or not target.is_relative_to(ROOT) or target.exists():
        raise ValueError("Use an existing workspace source and a new workspace report")
    original = source.read_bytes()
    analysis = analyze_report(json.loads(original))
    analysis["source_path"] = str(source)
    analysis["source_sha256"] = hashlib.sha256(original).hexdigest()
    analysis["source_unchanged_during_analysis"] = source.read_bytes() == original
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({name: profile["retrospective_case_acceptance_not_outfit_quality"]
                      for name, profile in analysis["profiles"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
