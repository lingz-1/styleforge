"""Grade and describe the preregistered 24-case post-change A/B confirmation."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/supplement_v1/scripts"))
import analyze_context_ab as base  # noqa: E402

OUT = ROOT / "artifacts/evaluation/validation_v1/confirmation_ab"
SAMPLE = ROOT / "experiments/validation_v1/data/confirmation_sample.json"
PROTOCOL = ROOT / "experiments/validation_v1/PROTOCOL.md"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main() -> None:
    # All reused helpers resolve these module globals.
    base.OUT = OUT
    sample = base.read_json(SAMPLE)
    ids = list(sample["selected_case_ids"])
    manifest = base.read_json(base.MANIFEST)
    by_id = {str(c["case_id"]): c for c in manifest["cases"]}
    cases = {cid: by_id[cid] for cid in ids}
    if len(cases) != 24:
        raise RuntimeError("sample does not contain 24 unique manifest cases")
    for arm in ("full", "compact"):
        execution = base.read_json(OUT / arm / "execution.json")
        judge = base.read_json(OUT / arm / "judge.json")
        if execution.get("selected_case_count") != 24:
            raise RuntimeError(f"{arm}: unexpected execution selected count {execution.get('selected_case_count')}")
        if judge.get("completed_case_count") != 24 or judge.get("error_case_count") != 0:
            raise RuntimeError(
                f"{arm}: judge incomplete: completed={judge.get('completed_case_count')} "
                f"errors={judge.get('error_case_count')}"
            )
        graded = base.grade_report(execution, judge, manifest_path=base.MANIFEST, artifacts_path=base.ARTIFACTS)
        if graded.get("judge_status") != "complete":
            raise RuntimeError(f"{arm}: judge grading incomplete: {graded.get('judge_status')}")
        if graded.get("full_oracle_grading_complete") is not True:
            raise RuntimeError(f"{arm}: oracle grading incomplete for selected cases")
        base.write_json(OUT / arm / "grades.json", graded)
    grades = {arm: base.read_json(OUT / arm / "grades.json") for arm in ("full", "compact")}
    rows = {arm: base.collect_per_case_rows(arm, cases, grades[arm]["grades"]) for arm in ("full", "compact")}
    if set(rows["full"]) != set(ids) or set(rows["compact"]) != set(ids):
        raise RuntimeError(f"missing per-case data: {len(rows['full'])} / {len(rows['compact'])}")
    for arm in ("full", "compact"):
        base.write_json(OUT / arm / "per_case.json", rows[arm])
    rendered_full = [cid for cid in ids if rows["full"][cid]["summary_rendered"]]
    rendered_compact = [cid for cid in ids if rows["compact"][cid]["summary_rendered"]]
    arms = {}
    for arm in ("full", "compact"):
        summary_arm = base.aggregate_arm(arm, rows[arm], grades[arm]["grades"])
        summary_arm["judge_usage"] = base.aggregate_judge(arm)
        gen_tokens = summary_arm["tokens"]["total_tokens"]
        judge_tokens = summary_arm["judge_usage"]["total_tokens"]
        generation_latency_ms = sum(row["latency_ms"] for row in rows[arm].values())
        summary_arm["total_tokens_generation_plus_judge"] = gen_tokens + judge_tokens
        summary_arm["total_recorded_latency_ms_generation_plus_judge"] = (
            generation_latency_ms + summary_arm["judge_usage"]["latency_ms_sum"]
        )
        arms[arm] = summary_arm
    summary = {
        "schema_version": "validation.confirmation_ab_summary.v1",
        "status": "completed_descriptive_only",
        "interpretation": (
            "small post-change paired confirmation on 24 previously used locked cases; exploratory/descriptive, "
            "not an unseen test set, noninferiority trial, or replacement for the formal results"
        ),
        "evaluated_git_head": git("rev-parse", "HEAD"),
        "product_code_commit": "913752694e2e90419cab25f2629112de0802fdb3",
        "sample_path": "experiments/validation_v1/data/confirmation_sample.json",
        "sample_sha256": hashlib.sha256(SAMPLE.read_bytes()).hexdigest(),
        "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        "seed": sample["seed"],
        "selected_case_ids": ids,
        "selected_task_types": dict(sorted(Counter(cases[c]["task_type"] for c in ids).items())),
        "rendered_summary": {
            "full_ids": rendered_full,
            "compact_ids": rendered_compact,
            "same_set": set(rendered_full) == set(rendered_compact),
            "by_task_type": dict(sorted(Counter(cases[c]["task_type"] for c in rendered_full).items())),
        },
        "arm_summaries": arms,
        "all_cases": base.paired(rows["full"], rows["compact"], ids),
        "rendered_cases": base.paired(rows["full"], rows["compact"], rendered_full),
        "per_case_outcomes": [
            {
                "case_id": cid,
                "task_type": cases[cid]["task_type"],
                "rendered": rows["full"][cid]["summary_rendered"],
                "full_execution_status": rows["full"][cid]["execution_status"],
                "compact_execution_status": rows["compact"][cid]["execution_status"],
                "full_strict": rows["full"][cid]["strict_task_success"],
                "compact_strict": rows["compact"][cid]["strict_task_success"],
                "full_business": rows["full"][cid]["business_task_success"],
                "compact_business": rows["compact"][cid]["business_task_success"],
                "full_tokens": rows["full"][cid]["tokens"]["total_tokens"],
                "compact_tokens": rows["compact"][cid]["tokens"]["total_tokens"],
                "full_latency_ms": rows["full"][cid]["latency_ms"],
                "compact_latency_ms": rows["compact"][cid]["latency_ms"],
            }
            for cid in ids
        ],
    }
    base.write_json(OUT / "summary.json", summary)
    print(json.dumps({
        "evaluated_git_head": summary["evaluated_git_head"],
        "selected_task_types": summary["selected_task_types"],
        "rendered_summary": summary["rendered_summary"],
        "full": {k: arms["full"][k] for k in ("strict_true", "business_true", "fully_graded", "tokens", "judge_usage", "total_tokens_generation_plus_judge", "guard", "wardrobe")},
        "compact": {k: arms["compact"][k] for k in ("strict_true", "business_true", "fully_graded", "tokens", "judge_usage", "total_tokens_generation_plus_judge", "guard", "wardrobe")},
        "all_paired": summary["all_cases"]["outcomes"],
        "rendered_paired": summary["rendered_cases"]["outcomes"],
        "continuous": summary["rendered_cases"]["continuous"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
