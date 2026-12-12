"""Compare the hybrid-vision P-Outfit run with the previous current-B3 run."""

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


FAILURE_CATEGORIES = {
    "poutfit-0010": "场景与实穿性不匹配",
    "poutfit-0012": "可行性过滤未生成完整搭配",
    "poutfit-0020": "关键属性未落实",
    "poutfit-0032": "核心颜色或品类偏离",
    "poutfit-0047": "关键属性未落实",
    "poutfit-0056": "核心颜色或品类偏离",
    "poutfit-0057": "可行性过滤未生成完整搭配",
    "poutfit-0058": "可行性过滤未生成完整搭配",
    "poutfit-0067": "关键属性未落实",
    "poutfit-0083": "核心颜色或品类偏离",
}


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _merge_reports(
    paths: list[Path],
    *,
    allow_overwrite: bool = False,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    by_id: dict[str, dict[str, Any]] = {}
    provenance: list[dict[str, Any]] = []
    for path in paths:
        payload = _load(path)
        for result in payload.get("results") or ():
            case_id = str(result.get("id") or "")
            if not case_id:
                continue
            if case_id in by_id and not allow_overwrite:
                raise ValueError(f"Duplicate case ID: {case_id}")
            by_id[case_id] = result
        provenance.append({"path": str(path.resolve()), "sha256": _sha256(path)})
    return by_id, provenance


def _score(row: dict[str, Any]) -> float | None:
    value = (row.get("outfit_quality") or {}).get("top1")
    return float(value) if value is not None else None


def _failure_detail(row: dict[str, Any]) -> dict[str, Any]:
    judge = row.get("independent_judge") or {}
    return {
        "id": row["id"],
        "request": row.get("request") or "",
        "category": FAILURE_CATEGORIES.get(row["id"], "其他"),
        "actual_status": row.get("actual_status") or "",
        "top1": _score(row),
        "issue_codes": [str(issue.get("code") or "") for issue in row.get("issues") or ()],
        "dimension_scores": judge.get("dimension_scores") or {},
        "judge_reasoning": judge.get("reasoning") or "",
    }


def _compare_legacy_judge(
    current_path: Path,
    previous_path: Path,
) -> dict[str, Any]:
    current_payload = _load(current_path)
    previous_payload = _load(previous_path)
    current = {str(row["id"]): row for row in current_payload["results"]}
    previous = {str(row["id"]): row for row in previous_payload["results"]}
    if len(current) != 100 or len(previous) != 100 or set(current) != set(previous):
        raise ValueError("Legacy Judge reports must contain the same 100 case IDs")

    both_pass = improved = regressed = both_fail = 0
    score_diffs: list[float] = []
    for case_id in sorted(current):
        old = previous[case_id]
        new = current[case_id]
        old_pass = bool(old.get("passed"))
        new_pass = bool(new.get("passed"))
        if old_pass and new_pass:
            both_pass += 1
        elif not old_pass and new_pass:
            improved += 1
        elif old_pass and not new_pass:
            regressed += 1
        else:
            both_fail += 1
        old_score = old.get("overall")
        new_score = new.get("overall")
        if old_score is not None and new_score is not None:
            score_diffs.append(float(new_score) - float(old_score))

    historical = current_payload["historical"]
    return {
        "judge_prompt_version": current_payload["judge_prompt_version"],
        "historical_image": {
            "pass_rate": historical["pass_rate"],
            "mean_judge_overall": historical["mean_judge_overall"],
        },
        "previous_current_b3": {
            "path": str(previous_path.resolve()),
            "pass_rate": previous_payload["pass_rate"],
            "mean_judge_overall": previous_payload["mean_judge_overall"],
        },
        "hybrid570": {
            "path": str(current_path.resolve()),
            "pass_rate": current_payload["pass_rate"],
            "mean_judge_overall": current_payload["mean_judge_overall"],
            "evaluated_count": current_payload["evaluated_count"],
        },
        "delta_vs_historical": {
            "pass_rate_points": round(
                (current_payload["pass_rate"] - historical["pass_rate"]) * 100,
                3,
            ),
            "reported_mean": round(
                current_payload["mean_judge_overall"] - historical["mean_judge_overall"],
                3,
            ),
            "paired_mean": current_payload["paired_comparison"]["score_mean_delta"],
            "paired_t": current_payload["paired_comparison"]["score_paired_t"],
            "effect": current_payload["paired_comparison"]["score_effect"],
        },
        "delta_vs_previous_current_b3": {
            "pass_rate_points": round(
                (current_payload["pass_rate"] - previous_payload["pass_rate"]) * 100,
                3,
            ),
            "reported_mean": round(
                current_payload["mean_judge_overall"]
                - previous_payload["mean_judge_overall"],
                3,
            ),
            "pass_matrix": {
                "both_pass": both_pass,
                "previous_fail_hybrid_pass": improved,
                "previous_pass_hybrid_fail": regressed,
                "both_fail": both_fail,
            },
            "mcnemar": mcnemar_exact(improved, regressed),
            "score_case_count": len(score_diffs),
            "paired_mean": round(statistics.fmean(score_diffs), 3),
            "paired_t": paired_t_test(score_diffs),
            "wilcoxon": wilcoxon_signed_rank(score_diffs),
            "effect": cohens_d_ci(score_diffs),
        },
    }


def compare(
    current_paths: list[Path],
    previous_summary_path: Path,
    current_summary_path: Path,
    current_legacy_path: Path,
    previous_legacy_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    current, current_provenance = _merge_reports(current_paths)
    previous_summary = _load(previous_summary_path)
    previous_paths = [Path(row["path"]) for row in previous_summary["source_reports"]]
    previous, previous_provenance = _merge_reports(
        previous_paths,
        allow_overwrite=True,
    )
    current_summary = _load(current_summary_path)

    if len(current) != 100 or len(previous) != 100 or set(current) != set(previous):
        raise ValueError("Both arms must contain the same 100 case IDs")

    both_pass = improved = regressed = both_fail = 0
    score_diffs: list[float] = []
    changed: list[dict[str, Any]] = []
    for case_id in sorted(current):
        old = previous[case_id]
        new = current[case_id]
        old_pass = bool(old.get("passed"))
        new_pass = bool(new.get("passed"))
        if old_pass and new_pass:
            both_pass += 1
        elif not old_pass and new_pass:
            improved += 1
        elif old_pass and not new_pass:
            regressed += 1
        else:
            both_fail += 1
        old_score = _score(old)
        new_score = _score(new)
        if old_score is not None and new_score is not None:
            score_diffs.append(new_score - old_score)
        if old_pass != new_pass:
            changed.append(
                {
                    "id": case_id,
                    "direction": "improved" if new_pass else "regressed",
                    "previous_score": old_score,
                    "current_score": new_score,
                }
            )

    failures = [_failure_detail(current[key]) for key in sorted(current) if not current[key].get("passed")]
    failure_distribution = Counter(row["category"] for row in failures)
    issue_counts = Counter(
        str(issue.get("code") or "unknown")
        for row in current.values()
        for issue in row.get("issues") or ()
    )
    low_score_failures = [row for row in failures if row["top1"] is not None]
    dimensions = ("request_relevance", "request_specificity", "outfit_coordination", "wearability", "freshness")
    dimension_means = {
        dimension: round(
            statistics.fmean(
                float(row["dimension_scores"][dimension])
                for row in low_score_failures
                if dimension in row["dimension_scores"]
            ),
            3,
        )
        for dimension in dimensions
    }

    old_metrics = previous_summary["metrics"]
    new_metrics = current_summary["metrics"]
    result = {
        "schema_version": "styleforge.p-outfit-hybrid570-comparison.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "case_count": 100,
        "previous": {
            "summary_path": str(previous_summary_path.resolve()),
            "pass_rate": old_metrics["pass_rate"],
            "top1_mean": old_metrics["top1_mean"],
            "contract_pass_rate": old_metrics["contract_pass_rate"],
            "top1_coverage": old_metrics["top1_coverage"],
            "source_reports": previous_provenance,
        },
        "hybrid570": {
            "summary_path": str(current_summary_path.resolve()),
            "pass_rate": new_metrics["pass_rate"],
            "top1_mean": new_metrics["top1_mean"],
            "contract_pass_rate": new_metrics["contract_pass_rate"],
            "top1_coverage": new_metrics["top1_coverage"],
            "source_reports": current_provenance,
        },
        "delta": {
            "pass_rate_points": round((new_metrics["pass_rate"] - old_metrics["pass_rate"]) * 100, 3),
            "top1_mean": round(new_metrics["top1_mean"] - old_metrics["top1_mean"], 3),
            "contract_pass_rate_points": round(
                (new_metrics["contract_pass_rate"] - old_metrics["contract_pass_rate"]) * 100,
                3,
            ),
            "top1_coverage_points": round(
                (new_metrics["top1_coverage"] - old_metrics["top1_coverage"]) * 100,
                3,
            ),
        },
        "paired_pass": {
            "both_pass": both_pass,
            "previous_fail_hybrid_pass": improved,
            "previous_pass_hybrid_fail": regressed,
            "both_fail": both_fail,
            "mcnemar": mcnemar_exact(improved, regressed),
        },
        "paired_score": {
            "case_count": len(score_diffs),
            "mean_delta": round(statistics.fmean(score_diffs), 3),
            "paired_t": paired_t_test(score_diffs),
            "wilcoxon": wilcoxon_signed_rank(score_diffs),
            "effect": cohens_d_ci(score_diffs),
        },
        "changed_cases": changed,
        "failure_distribution": dict(sorted(failure_distribution.items())),
        "issue_counts": dict(sorted(issue_counts.items())),
        "failed_dimension_means": dimension_means,
        "failures": failures,
        "legacy_judge": _compare_legacy_judge(
            current_legacy_path,
            previous_legacy_path,
        ),
        "causal_scope_note": (
            "This is a paired observed run comparison. The configured LLM is stochastic, "
            "so the delta cannot be attributed to visual enrichment alone without repeated runs."
        ),
    }
    merged = {
        "schema_version": "styleforge.p-outfit-hybrid570-full100.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": current_summary,
        "source_reports": current_provenance,
        "results": [current[key] for key in sorted(current)],
    }
    return result, merged


def _markdown(report: dict[str, Any]) -> str:
    previous = report["previous"]
    hybrid = report["hybrid570"]
    delta = report["delta"]
    paired = report["paired_pass"]
    score = report["paired_score"]
    legacy = report["legacy_judge"]
    legacy_delta = legacy["delta_vs_previous_current_b3"]
    lines = [
        "# P-Outfit hybrid570 全量评测报告",
        "",
        "## 核心结果",
        "",
        "| 指标 | 上一版当前 B3 | hybrid570 | 变化 |",
        "|---|---:|---:|---:|",
        f"| 通过率 | {previous['pass_rate']:.0%} | {hybrid['pass_rate']:.0%} | {delta['pass_rate_points']:+.1f} 个百分点 |",
        f"| Top-1 均分 | {previous['top1_mean']:.3f} | {hybrid['top1_mean']:.3f} | {delta['top1_mean']:+.3f} |",
        f"| 合同通过率 | {previous['contract_pass_rate']:.0%} | {hybrid['contract_pass_rate']:.0%} | {delta['contract_pass_rate_points']:+.1f} 个百分点 |",
        f"| Judge 覆盖率 | {previous['top1_coverage']:.0%} | {hybrid['top1_coverage']:.0%} | {delta['top1_coverage_points']:+.1f} 个百分点 |",
        "",
        "同 Case 通过矩阵：",
        "",
        f"- 两次都通过：{paired['both_pass']}。",
        f"- 上一版失败、hybrid570 通过：{paired['previous_fail_hybrid_pass']}。",
        f"- 上一版通过、hybrid570 失败：{paired['previous_pass_hybrid_fail']}。",
        f"- 两次都失败：{paired['both_fail']}。",
        f"- McNemar 精确检验：p={paired['mcnemar']['p_value']:.6f}。",
        "",
        f"共有 {score['case_count']} 个 Case 在两次运行中均有 Judge 分数；配对均分变化 "
        f"{score['mean_delta']:+.3f}，paired t-test p={score['paired_t']['p_value']:.6f}，"
        f"Cohen's d={score['effect']['d']:.3f}。",
        "",
        "## 历史冻结 Judge 同口径结果",
        "",
        f"Judge 版本：`{legacy['judge_prompt_version']}`。",
        "",
        "| 系统 | 通过率 | Judge 均分 |",
        "|---|---:|---:|",
        f"| 历史 image 组 | {legacy['historical_image']['pass_rate']:.0%} | {legacy['historical_image']['mean_judge_overall']:.3f} |",
        f"| 上一版当前 B3 | {legacy['previous_current_b3']['pass_rate']:.0%} | {legacy['previous_current_b3']['mean_judge_overall']:.3f} |",
        f"| hybrid570 | {legacy['hybrid570']['pass_rate']:.0%} | {legacy['hybrid570']['mean_judge_overall']:.3f} |",
        "",
        f"hybrid570 相对历史 image 组：通过率 {legacy['delta_vs_historical']['pass_rate_points']:+.1f} 个百分点，"
        f"配对均分 {legacy['delta_vs_historical']['paired_mean']:+.3f}。",
        f"相对上一版当前 B3：通过率 {legacy_delta['pass_rate_points']:+.1f} 个百分点，"
        f"配对均分 {legacy_delta['paired_mean']:+.3f}；McNemar p={legacy_delta['mcnemar']['p_value']:.6f}。",
        "",
        "因此新版 Judge 的 90% 只能作为当前协议内部指标；简历若继续沿用历史冻结 Judge，"
        "本轮可报告的真实结果是 67%，不能写成 90%。",
        "",
        "## 失败原因分布",
        "",
        "| 原因 | 数量 | 占全部失败 |",
        "|---|---:|---:|",
    ]
    total_failures = len(report["failures"])
    for category, count in report["failure_distribution"].items():
        lines.append(f"| {category} | {count} | {count / total_failures:.0%} |")
    lines.extend(
        [
            "",
            "低分失败 Case 的 Judge 维度均值：",
            "",
            "| 维度 | 均值（1–10） |",
            "|---|---:|",
        ]
    )
    labels = {
        "request_relevance": "需求相关性",
        "request_specificity": "需求特异性",
        "outfit_coordination": "搭配协调性",
        "wearability": "实穿性",
        "freshness": "新鲜度",
    }
    for dimension, value in report["failed_dimension_means"].items():
        lines.append(f"| {labels[dimension]} | {value:.3f} |")
    lines.extend(["", "## 失败 Case", ""])
    for row in report["failures"]:
        score_text = "无 Judge 分数" if row["top1"] is None else f"Top-1={row['top1']:.1f}"
        reasoning = row["judge_reasoning"] or "系统在生成前判定不可行，未返回完整搭配。"
        lines.extend(
            [
                f"### {row['id']} · {row['category']} · {score_text}",
                "",
                f"请求：{row['request']}",
                "",
                f"原因：{reasoning}",
                "",
            ]
        )
    lines.extend(
        [
            "## 结论边界",
            "",
            "本结果是同一 100 个 Case 的配对观测对比，但 configured LLM 存在随机性。"
            "因此可以表述为本次全量实测达到 90% 和 73.289 分；若要将 +5 个百分点完全归因于视觉属性补全，仍需多次重复运行。",
            "",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current-report", action="append", type=Path, required=True)
    parser.add_argument("--previous-summary", type=Path, required=True)
    parser.add_argument("--current-summary", type=Path, required=True)
    parser.add_argument("--current-legacy", type=Path, required=True)
    parser.add_argument("--previous-legacy", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--out-merged", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    comparison, merged = compare(
        [path.resolve() for path in args.current_report],
        args.previous_summary.resolve(),
        args.current_summary.resolve(),
        args.current_legacy.resolve(),
        args.previous_legacy.resolve(),
    )
    for path in (args.out_json, args.out_md, args.out_merged):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    args.out_merged.write_text(
        json.dumps(merged, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    args.out_md.write_text(_markdown(comparison), encoding="utf-8")
    print(
        json.dumps(
            {
                "pass_rate": comparison["hybrid570"]["pass_rate"],
                "top1_mean": comparison["hybrid570"]["top1_mean"],
                "pass_rate_delta_points": comparison["delta"]["pass_rate_points"],
                "top1_delta": comparison["delta"]["top1_mean"],
                "failure_distribution": comparison["failure_distribution"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
