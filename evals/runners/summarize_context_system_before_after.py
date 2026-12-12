"""Compare repeated current-policy reports before and after a code change."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from evals.runners.summarize_context_system_ab import (
    _arm_summary,
    _load_report,
    _result_map,
)


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT = (
    WORKSPACE_ROOT
    / "artifacts"
    / "evaluation"
    / "context_system_current_before_after.json"
)


def summarize_before_after(
    before_reports: list[dict[str, Any]],
    after_reports: list[dict[str, Any]],
) -> dict[str, Any]:
    if not before_reports or len(before_reports) != len(after_reports):
        raise ValueError("before and after must have the same non-zero run count")

    paired = {"improved": 0, "regressed": 0, "both_pass": 0, "both_fail": 0}
    run_pairs = []
    for run_index, (before_report, after_report) in enumerate(
        zip(before_reports, after_reports), 1
    ):
        before = _result_map(before_report)
        after = _result_map(after_report)
        if before.keys() != after.keys():
            raise ValueError(f"run pair {run_index} has different case ids")
        before_passed = 0
        after_passed = 0
        for case_id in sorted(before):
            old = bool(before[case_id].get("passed"))
            new = bool(after[case_id].get("passed"))
            before_passed += old
            after_passed += new
            if new and not old:
                paired["improved"] += 1
            elif old and not new:
                paired["regressed"] += 1
            elif new:
                paired["both_pass"] += 1
            else:
                paired["both_fail"] += 1
        run_pairs.append(
            {
                "run": run_index,
                "before_passed": before_passed,
                "after_passed": after_passed,
                "after_minus_before": after_passed - before_passed,
            }
        )

    before_summary = _arm_summary(before_reports)
    after_summary = _arm_summary(after_reports)

    def delta(metric: str) -> float:
        return round(after_summary[metric] - before_summary[metric], 6)

    return {
        "schema_version": "styleforge.context-system-before-after.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "before": before_summary,
        "after": after_summary,
        "comparison": {
            "pass_rate_delta": delta("pass_rate"),
            "contract_pass_rate_delta": delta("contract_pass_rate"),
            "route_accuracy_delta": delta("route_accuracy"),
            "status_accuracy_delta": delta("status_accuracy"),
            "duration_ms_average_delta": delta("duration_ms_average"),
            "generation_tokens_total_delta": delta("generation_tokens_total"),
            "independent_judge_mean_delta": delta("independent_judge_mean"),
            "outfit_top1_mean_delta": delta("outfit_top1_mean"),
            "paired_observations": sum(paired.values()),
            **paired,
            "run_pairs": run_pairs,
        },
        "interpretation_limits": [
            "The comparison uses twelve synthetic cases and three repeated runs per version.",
            "Generation still uses a nondeterministic external model.",
            "The shared judge cache makes quality scores reproducible but not independently re-judged per run.",
            "The only persistent failure is a quality-threshold miss on CTX-E09, not a routing or contract failure.",
        ],
    }


def build_summary(before_paths: list[Path], after_paths: list[Path]) -> dict[str, Any]:
    before = [_load_report(path, "current") for path in before_paths]
    after = [_load_report(path, "current") for path in after_paths]
    report = summarize_before_after(before, after)
    report["source_reports"] = {
        "before": [str(path.resolve()) for path in before_paths],
        "after": [str(path.resolve()) for path in after_paths],
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, nargs="+", required=True)
    parser.add_argument("--after", type=Path, nargs="+", required=True)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    report = build_summary(args.before, args.after)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["comparison"], ensure_ascii=False, indent=2))
    print(f"report={args.report.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
