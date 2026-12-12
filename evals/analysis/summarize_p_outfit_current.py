"""Merge resumable current-system P-Outfit reports and compare the legacy image arm."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any

from evals.analysis.analyze_p_outfit import (
    cohens_d_ci,
    mcnemar_exact,
    paired_t_test,
    wilcoxon_signed_rank,
)


DEFAULT_HISTORICAL = Path("artifacts/evaluation/p_outfit.json")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(report_paths: list[Path], historical_path: Path) -> dict[str, Any]:
    if not report_paths:
        raise ValueError("At least one current report is required")
    by_id: dict[str, dict[str, Any]] = {}
    provenance: list[dict[str, Any]] = []
    for path in report_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("variant") != "B3" or payload.get("mode") != "configured":
            raise ValueError(f"Unsupported report arm: {path}")
        for result in payload.get("results") or ():
            case_id = str(result.get("id") or "")
            if case_id:
                by_id[case_id] = result
        provenance.append({"path": str(path.resolve()), "sha256": _sha256(path)})
    results = [by_id[key] for key in sorted(by_id)]
    top1 = [float(row["outfit_quality"]["top1"]) for row in results
            if row.get("outfit_quality", {}).get("top1") is not None]
    mean_at_3 = [float(row["outfit_quality"]["mean_at_3"]) for row in results
                 if row.get("outfit_quality", {}).get("mean_at_3") is not None]
    issues = Counter(
        str(issue.get("code") or "unknown")
        for row in results
        for issue in row.get("issues") or ()
    )
    historical = json.loads(historical_path.read_text(encoding="utf-8"))
    legacy = historical["modes"]["image"]["metrics"]
    legacy_by_id = {
        str(row["id"]): row for row in historical["modes"]["image"]["per_case"]
    }
    count = len(results)
    passed = sum(bool(row.get("passed")) for row in results)
    pass_rate = passed / count if count else 0.0
    top1_mean = statistics.fmean(top1) if top1 else 0.0
    legacy_pass_rate = float(legacy["pass_rate"])
    legacy_mean = float(legacy["mean_judge_overall"])
    score_diffs: list[float] = []
    paired_current_scores: list[float] = []
    paired_legacy_scores: list[float] = []
    legacy_fail_current_pass = 0
    legacy_pass_current_fail = 0
    both_pass = 0
    both_fail = 0
    for row in results:
        old = legacy_by_id.get(str(row["id"]))
        if old is None:
            continue
        old_pass = bool(old.get("passed"))
        new_pass = bool(row.get("passed"))
        if old_pass and new_pass:
            both_pass += 1
        elif old_pass:
            legacy_pass_current_fail += 1
        elif new_pass:
            legacy_fail_current_pass += 1
        else:
            both_fail += 1
        current_score = row.get("outfit_quality", {}).get("top1")
        legacy_score = old.get("judge_overall")
        if current_score is not None and legacy_score is not None:
            current_value = float(current_score)
            legacy_value = float(legacy_score)
            paired_current_scores.append(current_value)
            paired_legacy_scores.append(legacy_value)
            score_diffs.append(current_value - legacy_value)
    paired_score_mean_delta = statistics.fmean(score_diffs) if score_diffs else 0.0
    return {
        "schema_version": "styleforge.p-outfit-current-summary.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "arm": {"variant": "B3", "mode": "configured", "context_policy": "current"},
        "source_reports": provenance,
        "case_count": count,
        "case_ids": [row["id"] for row in results],
        "passed_count": passed,
        "failed_case_ids": [row["id"] for row in results if not row.get("passed")],
        "metrics": {
            "pass_rate": round(pass_rate, 6),
            "contract_pass_rate": round(
                sum(bool(row.get("contract_pass")) for row in results) / count, 6
            ) if count else 0.0,
            "route_accuracy": round(
                sum(row.get("actual_route") == row.get("expected_route") for row in results)
                / count, 6
            ) if count else 0.0,
            "status_accuracy": round(
                sum(row.get("actual_status") == row.get("expected_status") for row in results)
                / count, 6
            ) if count else 0.0,
            "top1_coverage": round(len(top1) / count, 6) if count else 0.0,
            "top1_mean": round(top1_mean, 3),
            "mean_at_3_coverage": round(len(mean_at_3) / count, 6) if count else 0.0,
            "mean_at_3": round(statistics.fmean(mean_at_3), 3) if mean_at_3 else 0.0,
            "issue_counts": dict(sorted(issues.items())),
        },
        "historical_image_arm": {
            "report_path": str(historical_path.resolve()),
            "report_sha256": _sha256(historical_path),
            "case_count": int(legacy["n_cases"]),
            "pass_rate": legacy_pass_rate,
            "mean_judge_overall": legacy_mean,
        },
        "delta_vs_historical": {
            "pass_rate_points": round((pass_rate - legacy_pass_rate) * 100.0, 3),
            "reported_top1_mean": round(top1_mean - legacy_mean, 3),
        },
        "paired_comparison": {
            "pass_matrix": {
                "both_pass": both_pass,
                "legacy_fail_current_pass": legacy_fail_current_pass,
                "legacy_pass_current_fail": legacy_pass_current_fail,
                "both_fail": both_fail,
            },
            "pass_mcnemar": mcnemar_exact(
                legacy_fail_current_pass,
                legacy_pass_current_fail,
            ),
            "score_case_count": len(score_diffs),
            "legacy_score_mean": (
                round(statistics.fmean(paired_legacy_scores), 3)
                if paired_legacy_scores else 0.0
            ),
            "current_score_mean": (
                round(statistics.fmean(paired_current_scores), 3)
                if paired_current_scores else 0.0
            ),
            "score_mean_delta": round(paired_score_mean_delta, 3),
            "score_paired_t": paired_t_test(score_diffs),
            "score_wilcoxon": wilcoxon_signed_rank(score_diffs),
            "score_effect": cohens_d_ci(score_diffs),
            "score_scope_note": (
                "Score tests include only cases with a judge score in both arms; "
                "pass-rate McNemar includes every matched case."
            ),
        },
        "scope_note": (
            "Partial summaries are engineering pilots, not population estimates. "
            "Only case_count=100 supports the frozen full-suite comparison."
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="append", type=Path, required=True)
    parser.add_argument("--historical", type=Path, default=DEFAULT_HISTORICAL)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = summarize(
        [path.resolve() for path in args.report],
        args.historical.resolve(),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "out": str(args.out.resolve()),
        "case_count": summary["case_count"],
        "pass_rate": summary["metrics"]["pass_rate"],
        "top1_mean": summary["metrics"]["top1_mean"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
