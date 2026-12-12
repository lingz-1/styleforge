"""Freeze and summarize complete paired validation runs without case selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps" / "api"))


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _output(path: Path, value: Any) -> None:
    path = path.resolve()
    if not path.is_relative_to(ROOT) or path.exists():
        raise ValueError("Output must be a new file inside the workspace")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def rate(successes: int, count: int) -> dict[str, Any]:
    if count == 0:
        return {"successes": successes, "denominator": 0, "rate": None, "wilson95": None}
    p, z = successes / count, 1.959964
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    margin = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return {"successes": successes, "denominator": count, "rate": round(p, 6),
            "wilson95": [round(center - margin, 6), round(center + margin, 6)]}


def distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "minimum": None,
                "maximum": None}
    ordered = sorted(values)
    return {"count": len(values), "mean": round(statistics.fmean(values), 4),
            "p50": ordered[math.ceil(len(values) * .5) - 1],
            "p95": ordered[math.ceil(len(values) * .95) - 1],
            "minimum": ordered[0], "maximum": ordered[-1]}


def outfit_scores(row: dict[str, Any]) -> dict[int, float]:
    """Do not promote rank 2 to Top1 when the rank 1 judge failed."""
    return {int(judge["rank"]): float(judge["overall"])
            for judge in row.get("outfit_judges", [])
            if isinstance(judge.get("overall"), (int, float))
            and judge.get("profile") == "outfit" and judge.get("rank") in (1, 2, 3)}


def _outfit_count(row: dict[str, Any]) -> int:
    return int((row.get("outfit_quality") or {}).get("outfit_count") or 0)


def summarize(rows: list[dict[str, Any]], cases: dict[str, dict[str, Any]]) -> dict[str, Any]:
    eligible = [r for r in rows if r.get("quality_eligible")]
    # Keep task-level and per-outfit rubrics separate, even on the primary track.
    outfits = [r for r in rows if cases[r["id"]]["expected_route"]
               in {"outfit_recommend", "item_advice"}
               and cases[r["id"]]["expected_status"] == "completed"]
    top1 = [outfit_scores(r)[1] for r in outfits if 1 in outfit_scores(r)]
    complete_three = [r for r in outfits if _outfit_count(r) >= 3
                      and set(outfit_scores(r)) == {1, 2, 3}]
    all_scores = [score for r in outfits for score in outfit_scores(r).values()]

    def hard_pass(row: dict[str, Any], rank: int) -> bool:
        validity = (row.get("outfit_quality") or {}).get("hard_valid_at_3", [])
        return (len(validity) >= rank and bool(validity[rank - 1])
                and row.get("actual_route") == row.get("expected_route"))

    def individual_passes(row: dict[str, Any]) -> int:
        return sum(score >= 70 and hard_pass(row, rank)
                   for rank, score in outfit_scores(row).items())

    eligible_three = [r for r in outfits if r.get("quality_eligible")]
    task_rows = [r for r in rows if (r.get("independent_judge") or {}).get("profile") == "task"]
    single_success = [r for r in rows if cases[r["id"]]["difficulty"] == "standard"
                      and not cases[r["id"]].get("pre_turns")
                      and r.get("expected_status") == r.get("actual_status") == "completed"
                      and r.get("contract_pass")]
    batch_failures = sum(sum(review.get("status") == "failed" for review in
                             ((r.get("runtime_debug") or {}).get("diagnostics") or {}).get(
                                 "batch_reviews", [])) for r in rows)
    return {
        "case_count": len(rows),
        "strict_system_pass": rate(sum(bool(r.get("passed")) for r in rows), len(rows)),
        "quality_pass_including_missing": rate(sum(r.get("quality_pass") is True
                                                  for r in eligible), len(eligible)),
        "quality_judge_coverage": rate(sum(isinstance(r.get("quality_pass"), bool)
                                           for r in eligible), len(eligible)),
        "contract_pass": rate(sum(bool(r.get("contract_pass")) for r in rows), len(rows)),
        "route_accuracy": rate(sum(r.get("actual_route") == r.get("expected_route")
                                    for r in rows), len(rows)),
        "hard_quality_issue_cases": rate(sum(bool(r.get("hard_quality_issues")) for r in rows),
                                         len(rows)),
        "status_counts": dict(Counter(str(r.get("actual_status")) for r in rows)),
        "outfit_quality": {
            "expected_completed_cases": len(outfits),
            "top1": distribution(top1), "top1_coverage": rate(len(top1), len(outfits)),
            "complete_three_judged_coverage": rate(len(complete_three), len(outfits)),
            "mean_at_3": distribution([statistics.fmean(outfit_scores(r).values())
                                        for r in complete_three]),
            "individual_scores": distribution(all_scores),
            "individual_quality_hard_pass_at_planned_3": rate(
                sum(individual_passes(r) for r in outfits), 3 * len(outfits)),
            "top1_quality_hard_pass_including_missing": rate(sum(
                outfit_scores(r).get(1, -1) >= 70 and hard_pass(r, 1) for r in outfits), len(outfits)),
            "all3_quality_hard_pass_including_missing": rate(sum(
                individual_passes(r) == 3 for r in outfits), len(outfits)),
            "at_least_one_quality_hard_pass_including_missing": rate(sum(
                individual_passes(r) > 0 for r in outfits), len(outfits)),
            "fully_feasible_expected_count": len(eligible_three),
            "fully_feasible_top1": distribution([outfit_scores(r)[1] for r in eligible_three
                                                  if 1 in outfit_scores(r)]),
            "fully_feasible_top1_coverage": rate(sum(1 in outfit_scores(r)
                                                     for r in eligible_three), len(eligible_three)),
            "fully_feasible_top1_pass_including_missing": rate(sum(
                outfit_scores(r).get(1, -1) >= 70 and hard_pass(r, 1)
                for r in eligible_three), len(eligible_three)),
        },
        "task_answer_scores_not_outfit_quality": distribution([
            float(r["independent_judge"]["overall"]) for r in task_rows
            if isinstance(r["independent_judge"].get("overall"), (int, float))]),
        "generation_ms_all_including_failures_and_preturns": distribution([
            float(r.get("duration_ms") or 0) for r in rows]),
        "generation_ms_standard_singleturn_contract_success": distribution([
            float(r.get("duration_ms") or 0) for r in single_success]),
        "standard_singleturn_contract_success_within_5s": rate(sum(
            float(r.get("duration_ms") or 0) <= 5000 for r in single_success), len(single_success)),
        "generation_calls_per_case_including_preturns": distribution([
            float((r.get("generation_llm_usage") or {}).get("logical_calls") or 0) for r in rows]),
        "per_turn_call_budget_above_10": rate(sum(float(r.get("llm_budget_call_count") or 0) > 10
                                                  for r in rows), len(rows)),
        "tool_failed_calls": sum(int((r.get("generation_tool_usage") or {}).get("failed_calls") or 0)
                                 for r in rows),
        "protocol_errors": sum(int((r.get("generation_protocol_usage") or {}).get("errors") or 0)
                               for r in rows),
        "batch_critic_failed_reviews": batch_failures,
        "generation_provider_attempts_recorded": sum(int((r.get("generation_llm_usage") or {}).get(
            "provider_attempts") or 0) for r in rows),
        "generation_tokens_recorded": sum(int((r.get("generation_llm_usage") or {}).get(
            "total_tokens") or 0) for r in rows),
        "judge_calls_recorded": sum(int(r.get("judge_call_count") or 0) for r in rows),
        "judge_tokens_recorded": sum(int((r.get("judge_llm_usage") or {}).get("total_tokens") or 0)
                                     for r in rows),
        "issue_counts": dict(Counter(issue for r in rows for issue in r.get("issue_categories", []))),
    }


def compare(b3: dict[str, Any], b2: dict[str, Any], cases: dict[str, dict[str, Any]]) -> dict[str, Any]:
    expected = set(cases)
    maps = {}
    for arm, report in (("B3", b3), ("B2", b2)):
        maps[arm] = {r["id"]: r for r in report["results"]}
        if set(maps[arm]) != expected or len(report["results"]) != len(expected):
            raise ValueError(f"{arm} must contain each frozen validation case exactly once")
        if report.get("variant") != arm:
            raise ValueError("Report variant mismatch")
    for field in ("vision_attributes", "judge_vision_attributes"):
        if b3.get(field, {}).get("sha256") != b2.get(field, {}).get("sha256"):
            raise ValueError(f"A/B fact protocol differs: {field}")
    for report in (b3, b2):
        if report.get("judge_cache", {}).get("enabled"):
            raise ValueError("Fresh-judge protocol forbids judge cache")
    arms = {}
    for arm, mapping in maps.items():
        rows = list(mapping.values())
        grouped: dict[str, dict[str, list]] = {key: defaultdict(list)
                                             for key in ("expected_route", "difficulty", "fixture", "quality_track")}
        for row in rows:
            for key in grouped:
                grouped[key][str(cases[row["id"]][key])].append(row)
        arms[arm] = {"overall": summarize(rows, cases), "strata": {
            key: {value: summarize(group, cases) for value, group in groups.items()}
            for key, groups in grouped.items()}}
    paired = []
    for case_id in cases:
        left, right = maps["B3"][case_id], maps["B2"][case_id]
        ls, rs = outfit_scores(left), outfit_scores(right)
        paired.append({"id": case_id, "route": cases[case_id]["expected_route"],
                       "B3_strict_pass": left["passed"], "B2_strict_pass": right["passed"],
                       "top1_delta_B3_minus_B2": ls[1] - rs[1] if 1 in ls and 1 in rs else None,
                       "B3_scores": ls, "B2_scores": rs,
                       "B3_status": left.get("actual_status"), "B2_status": right.get("actual_status"),
                       "B3_issues": left.get("issue_categories"), "B2_issues": right.get("issue_categories")})
    return {"schema_version": "styleforge.global-validation-analysis.v1", "arms": arms,
            "paired_top1_delta_complete_pairs_only": distribution([
                r["top1_delta_B3_minus_B2"] for r in paired if r["top1_delta_B3_minus_B2"] is not None]),
            "paired_strict_outcomes": dict(Counter(
                f"B3={r['B3_strict_pass']},B2={r['B2_strict_pass']}" for r in paired)),
            "cases": paired,
            "limitations": [
                "One run per arm; Wilson intervals do not account for wardrobe clustering or provider variation.",
                "Conditional score means exclude absent judges; coverage and full-denominator pass rates accompany them.",
                "Task-answer scores, including modification answers, are not final-outfit aesthetic quality scores.",
                "hard_valid_at_3 is the existing grader's finite item/category checks, not complete semantic compliance.",
                "Existing fixture feasibility is approximate and expected statuses are unchanged.",
                "Both arms share an independent-prompt judge from the same model, without human calibration.",
                "Validation has been used for development, and its wardrobes overlap historical holdout.",
                "Failure call/token accounting can undercount attempts whose diagnostics were not returned.",
            ]}


def freeze(path: Path, cases_path: Path, vision_path: Path) -> dict[str, Any]:
    from evals.quality_benchmark import load_quality_cases
    from evals.wardrobe_fixtures import load_fixture
    from evals.p_outfit_vision import load_visual_attribute_cache
    from styleforge.core.config import Settings
    from styleforge.llm.judge_prompts import JUDGE_PROMPT_VERSION

    loaded = [case for case in load_quality_cases(cases_path) if case.split == "validation"]
    if len(loaded) != 60 or any(case.requested_task_type for case in loaded):
        raise ValueError("Expected 60 validation cases without injected route answers")
    fixtures = {case.fixture: load_fixture(case.fixture) for case in loaded}
    visual = load_visual_attribute_cache(vision_path)
    settings = Settings.from_env()
    if not settings.deepseek_api_key:
        raise ValueError("Configured provider key unavailable")
    paths = [ROOT / "pyproject.toml", ROOT / "AGENTS.md", vision_path]
    for directory in (ROOT / "apps/api/styleforge", ROOT / "evals"):
        paths.extend(p for p in directory.rglob("*") if p.is_file()
                     and p.suffix in {".py", ".md", ".json"} and "__pycache__" not in p.parts)
    value = {
        "schema_version": "styleforge.global-validation-freeze.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True),
        "case_ids": [case.case_id for case in loaded], "split": "validation",
        "route_counts": dict(Counter(case.expected_route for case in loaded)),
        "difficulty_counts": dict(Counter(case.difficulty for case in loaded)),
        "fixture_counts": {name: {"items": len(f.items), "cases": sum(c.fixture == name for c in loaded),
                                  "visual_completed": sum(str(i.dataset_item_id) in visual for i in f.items)}
                           for name, f in fixtures.items()},
        "provider": {"model": settings.deepseek_model, "timeout": settings.deepseek_timeout,
                     "max_retries": settings.deepseek_max_retries},
        "agent_budget": {"calls": settings.agent_model_call_limit, "seconds": settings.agent_time_budget_seconds,
                         "call_seconds": settings.agent_model_call_timeout_seconds},
        "outfit_judge_version": JUDGE_PROMPT_VERSION,
        "task_judge_version": "source-hash-of-llm/system_judge.py",
        "repeat_count_per_arm": 1, "execution_order": ["B3", "B2"], "judge_cache": False,
        "quality_threshold": 70, "threshold_policy": "retain any existing per-case override",
        "production_changes_this_run": False,
        "file_sha256": {str(p.relative_to(ROOT)).replace('\\', '/'): _hash(p)
                        for p in sorted(set(paths))},
        "protocol": ["No case selection, retry-to-improve-score, threshold or production changes mid-run.",
                     "Isolated existing runner PostgreSQL schema; no writes to external dataset roots.",
                     "No new vision or embedding job; reuse frozen visual facts and existing retrieval runtime.",
                     "Report all 60 cases, missing results, six task strata and latency distributions.",
                     "Do not treat task-answer scores as outfit quality or this development run as unseen holdout."],
    }
    _output(path, value)
    return {key: value[key] for key in ("route_counts", "difficulty_counts", "fixture_counts", "provider", "agent_budget")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--cases", type=Path, default=ROOT / "evals/cases/system_quality_v3.json")
    parser.add_argument("--vision", type=Path, default=ROOT / "artifacts/evaluation/v3/p_outfit_vision_attributes_complete.json")
    parser.add_argument("--b3", type=Path)
    parser.add_argument("--b2", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.freeze:
        print(json.dumps(freeze(args.freeze, args.cases, args.vision), ensure_ascii=False, indent=2))
        return
    if not all((args.b3, args.b2, args.manifest, args.out)):
        parser.error("Analysis requires --b3 --b2 --manifest --out")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    changed = [name for name, expected in manifest["file_sha256"].items()
               if not (ROOT / name).is_file() or _hash(ROOT / name) != expected]
    if changed:
        raise ValueError(f"Frozen source/data changed: {changed}")
    cases = {c["id"]: c for c in json.loads(args.cases.read_text(encoding="utf-8"))["cases"]
             if c["split"] == "validation"}
    if set(cases) != set(manifest["case_ids"]):
        raise ValueError("Case selection differs from freeze")
    analysis = compare(json.loads(args.b3.read_text(encoding="utf-8")),
                       json.loads(args.b2.read_text(encoding="utf-8")), cases)
    analysis["source_reports"] = {"B3": {"path": str(args.b3), "sha256": _hash(args.b3)},
                                  "B2": {"path": str(args.b2), "sha256": _hash(args.b2)},
                                  "freeze_sha256": _hash(args.manifest)}
    _output(args.out, analysis)
    print(json.dumps({arm: summary["overall"] for arm, summary in analysis["arms"].items()},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
