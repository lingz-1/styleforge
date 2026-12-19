"""Normalize and summarize the three-arm context-compaction experiment.

Only derived character-count fields are normalized in the captured case files.
Captured runtime text, LLM outputs, token counts, and per-call diagnostics are
left unchanged. The legacy summary exposed ``total_chars`` as the *original*
total and divided by it using the compressed runtime alone. Version 2 derives
the final prompt size from the original total minus removed runtime plus the
new runtime, which is exact because the system prefix and user wrapper are
unchanged by runtime compaction.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/evaluation/context_compaction_v1"
ARMS = ("legacy_head_slice", "deterministic_guard", "rolling_llm")
PROFILES = ("moderate", "heavy")
ARM_LABELS = {
    "legacy_head_slice": "旧头切片",
    "deterministic_guard": "新确定性压缩",
    "rolling_llm": "LLM 滚动压缩（含降级）",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stats(values: Iterable[float]) -> dict[str, float | int | None]:
    items = [float(value) for value in values]
    if not items:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "n": len(items),
        "mean": round(statistics.mean(items), 2),
        "median": round(statistics.median(items), 2),
        "min": round(min(items), 2),
        "max": round(max(items), 2),
    }


def _rate(passed: int, total: int) -> float | None:
    return round(passed / total, 6) if total else None


def normalize_arm_metrics(case: dict[str, Any], arm: dict[str, Any]) -> dict[str, Any]:
    """Return v2 derived metrics; do not change the captured arm."""
    original = arm["metrics"]
    before_total = int(case["input"]["total_chars"])
    before_runtime = int(case["input"]["runtime_chars"])
    after_runtime = int(original["runtime_chars"])
    after_total = before_total - before_runtime + after_runtime
    corrected = dict(original)
    corrected.update(
        {
            "total_chars": after_total,
            "original_total_chars": before_total,
            "original_runtime_chars": before_runtime,
            "reduction_chars": before_total - after_total,
            "reduction_ratio": round(1 - after_total / before_total, 6),
            "runtime_reduction_ratio": round(1 - after_runtime / before_runtime, 6),
            "metrics_version": "total_chars_v2",
        }
    )
    return corrected


def normalize_case_in_place(path: Path, case: dict[str, Any]) -> bool:
    changed = False
    for name in ARMS:
        arm = case["arms"][name]
        if arm["metrics"].get("metrics_version") == "total_chars_v2":
            continue
        original = dict(arm["metrics"])
        arm.setdefault("metrics_original_v1", original)
        arm["metrics"] = normalize_arm_metrics(case, arm)
        changed = True
    if changed:
        temp = path.with_suffix(".normalized.tmp")
        temp.write_text(
            json.dumps(case, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        temp.replace(path)
    return changed


def load_cases(corpus: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    cases_dir = OUT / "cases"
    expected_ids = [case["case_id"] for case in corpus]
    files = sorted(cases_dir.glob("CONTEXT-C*.json"))
    observed_ids = [path.stem for path in files]
    if observed_ids != sorted(expected_ids):
        raise SystemExit(
            f"case coverage mismatch: expected {len(expected_ids)}, observed {len(observed_ids)}"
        )
    rows: list[dict[str, Any]] = []
    normalized_arms: dict[str, dict[str, Any]] = {}
    for case in corpus:
        case_id = case["case_id"]
        captured = json.loads((cases_dir / f"{case_id}.json").read_text(encoding="utf-8"))
        if captured["case_id"] != case_id or captured["profile"] != case["profile"]:
            raise SystemExit(f"case identity mismatch: {case_id}")
        norm: dict[str, Any] = {}
        for name in ARMS:
            arm = captured["arms"][name]
            norm[name] = normalize_arm_metrics(captured, arm)
            arm["metrics"] = norm[name]
        rows.append(captured)
        normalized_arms[case_id] = norm
    return rows, normalized_arms


def summarize_arm(
    rows: list[dict[str, Any]], arms: dict[str, dict[str, Any]], name: str
) -> dict[str, Any]:
    metrics = [arms[row["case_id"]][name] for row in rows]
    arm_rows = [row["arms"][name] for row in rows]
    n = len(rows)
    core_exact = sum(int(m["core_exact_sections"]) for m in metrics)
    core_expected = sum(int(m["core_expected_sections"]) for m in metrics)
    tokens = sum(int(m["core_tokens_present"]) for m in metrics)
    tokens_expected = sum(int(m["core_tokens_expected"]) for m in metrics)
    old_present = sum(int(m["old_keys_present"]) for m in metrics)
    old_expected = sum(int(m["old_keys_expected"]) for m in metrics)
    json_valid = sum(int(m["json_blocks_valid"]) for m in metrics)
    json_checked = sum(int(m["json_blocks_checked"]) for m in metrics)
    sections_exact = sum(int(m["original_sections_exact"]) for m in metrics)
    sections_expected = sum(int(m["original_sections_expected"]) for m in metrics)
    all_json_three = sum(
        int(m["json_blocks_valid"] == 3 and m["json_blocks_checked"] == 3) for m in metrics
    )
    missing_tokens = {
        row["case_id"]: metrics[index]["missing_core_tokens"]
        for index, row in enumerate(rows)
        if metrics[index]["missing_core_tokens"]
    }
    absent_sections = Counter()
    for m in metrics:
        for label in m.get("absent_section_labels", []):
            absent_sections[label] += 1
    return {
        "guard_status_counts": dict(Counter(a["status"] for a in arm_rows)),
        "used_llm_cases": sum(bool(a.get("used_llm")) for a in arm_rows),
        "summary_calls": sum(int(a.get("summary_calls", 0)) for a in arm_rows),
        "fallback_reason_counts": dict(
            Counter(
                str(a["compactor_fallback_reason"])
                for a in arm_rows
                if a.get("compactor_fallback_reason")
            )
        ),
        "preservation": {
            "all_core_sections_exact_cases": sum(bool(m["core_all_exact"]) for m in metrics),
            "core_exact_sections": core_exact,
            "core_sections_expected": core_expected,
            "core_section_exact_rate": _rate(core_exact, core_expected),
            "all_core_tokens_present_cases": sum(bool(m["core_all_tokens"]) for m in metrics),
            "core_tokens_present": tokens,
            "core_tokens_expected": tokens_expected,
            "core_token_presence_rate": _rate(tokens, tokens_expected),
            "missing_core_tokens_by_case": missing_tokens,
            "recent_grounding_exact_cases": sum(
                bool(m["recent_grounding_exact"]) for m in metrics
            ),
            "all_old_keys_retained_cases": sum(
                int(m["old_keys_present"] == m["old_keys_expected"] == 4) for m in metrics
            ),
            "old_keys_present": old_present,
            "old_keys_expected": old_expected,
            "old_key_retention_rate": _rate(old_present, old_expected),
            "json_blocks_valid": json_valid,
            "json_blocks_checked": json_checked,
            "json_blocks_expected": 3 * n,
            "all_three_json_blocks_valid_cases": all_json_three,
            "original_sections_exact": sections_exact,
            "original_sections_expected": sections_expected,
            "summary_heading_present_cases": sum(
                bool(m["summary_heading_present"]) for m in metrics
            ),
            "compaction_notice_present_cases": sum(
                bool(m["contains_compaction_notice"]) for m in metrics
            ),
            "absent_section_label_case_counts": dict(absent_sections),
        },
        "characters": {
            "runtime_chars": _stats(m["runtime_chars"] for m in metrics),
            "total_chars": _stats(m["total_chars"] for m in metrics),
            "reduction_chars": _stats(m["reduction_chars"] for m in metrics),
            "reduction_ratio": _stats(m["reduction_ratio"] for m in metrics),
            "runtime_reduction_ratio": _stats(
                m["runtime_reduction_ratio"] for m in metrics
            ),
        },
        "by_profile": {
            profile: {
                "cases": sum(row["profile"] == profile for row in rows),
                "runtime_chars": _stats(
                    arms[row["case_id"]][name]["runtime_chars"]
                    for row in rows
                    if row["profile"] == profile
                ),
                "total_chars": _stats(
                    arms[row["case_id"]][name]["total_chars"]
                    for row in rows
                    if row["profile"] == profile
                ),
                "reduction_ratio": _stats(
                    arms[row["case_id"]][name]["reduction_ratio"]
                    for row in rows
                    if row["profile"] == profile
                ),
                "runtime_reduction_ratio": _stats(
                    arms[row["case_id"]][name]["runtime_reduction_ratio"]
                    for row in rows
                    if row["profile"] == profile
                ),
                "all_core_sections_exact_cases": sum(
                    bool(arms[row["case_id"]][name]["core_all_exact"])
                    for row in rows
                    if row["profile"] == profile
                ),
                "all_old_keys_retained_cases": sum(
                    bool(arms[row["case_id"]][name]["old_keys_present"] == 4)
                    for row in rows
                    if row["profile"] == profile
                ),
            }
            for profile in PROFILES
        },
    }


def summarize_llm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    calls = [
        call
        for row in rows
        for call in row["arms"]["rolling_llm"].get("llm_calls", [])
    ]
    usage_keys = (
        "attempted_calls",
        "successful_calls",
        "failed_calls",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "recorded_latency_ms",
        "wall_ms",
        "retries",
        "provider_attempts",
    )
    usage: dict[str, int] = {key: 0 for key in usage_keys}
    for row in rows:
        arm_usage = row["arms"]["rolling_llm"].get("usage", {})
        for key in usage_keys:
            usage[key] += int(arm_usage.get(key, 0))
    return {
        "call_status_counts": dict(Counter(call["status"] for call in calls)),
        "call_count": len(calls),
        "returned_required_fields_on_success": sum(
            call["status"] == "ok"
            and all(key in call["returned_types"] for key in ("summary", "facts", "ids_and_values", "open_issues"))
            and call["returned_types"].get("summary") == "str"
            and all(call["returned_types"].get(key) == "list" for key in ("facts", "ids_and_values", "open_issues"))
            for call in calls
        ),
        "provider_attempts_total": usage["provider_attempts"],
        "retries_total": usage["retries"],
        "degraded_calls": sum(bool(call.get("degraded_reason")) for call in calls),
        "usage_total_over_cases": usage,
        "per_call": {
            "prompt_tokens": _stats(call.get("prompt_tokens", 0) for call in calls),
            "completion_tokens": _stats(call.get("completion_tokens", 0) for call in calls),
            "recorded_latency_ms": _stats(
                call.get("latency_ms", 0) for call in calls
            ),
            "wall_ms": _stats(call.get("wall_ms", 0) for call in calls),
        },
        "mean_calls_per_llm_case": round(
            usage["attempted_calls"] / max(1, sum(bool(row["arms"]["rolling_llm"]["used_llm"]) for row in rows)),
            2,
        ),
    }


def build_summary(
    corpus: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    arms: dict[str, dict[str, Any]],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "experiment": "context_compaction_v1",
        "summary_generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "metrics_version": "total_chars_v2",
        "scope": "synthetic, component-level, single first compaction; not end-to-end outfit success",
        "dataset": {
            "cases": len(rows),
            "profiles": dict(Counter(row["profile"] for row in rows)),
            "corpus_sha256": hashlib.sha256(
                (ROOT / "experiments/context_compaction_v1/data/context_corpus.jsonl").read_bytes()
            ).hexdigest(),
        },
        "experimental_control": {
            "same_corpus_and_stable_prefix": True,
            "agent": metadata.get("agent"),
            "char_budget": metadata.get("char_budget"),
            "hard_limit": metadata.get("hard_limit"),
            "api": metadata.get("api"),
            "code": metadata.get("code"),
        },
        "arms": {
            name: summarize_arm(rows, arms, name) for name in ARMS
        },
        "rolling_llm_calls": summarize_llm(rows),
        "derived_case_files_sha256": {
            row["case_id"]: _sha256(OUT / "cases" / f"{row['case_id']}.json")
            for row in rows
        },
    }


def write_per_case_csv(
    corpus: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    arms: dict[str, dict[str, Any]],
) -> Path:
    path = OUT / "per_case.csv"
    fields = [
        "case_id",
        "profile",
        "input_runtime_chars",
        "input_total_chars",
        "arm",
        "guard_status",
        "used_llm",
        "summary_calls",
        "fallback_reason",
        "runtime_chars",
        "total_chars",
        "runtime_reduction_ratio",
        "total_reduction_ratio",
        "core_exact_sections",
        "core_tokens_present",
        "old_keys_present",
        "old_keys_expected",
        "recent_grounding_exact",
        "json_blocks_valid",
        "json_blocks_checked",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "recorded_latency_ms",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            for name in ARMS:
                arm = row["arms"][name]
                metrics = arms[row["case_id"]][name]
                usage = arm.get("usage", {})
                writer.writerow(
                    {
                        "case_id": row["case_id"],
                        "profile": row["profile"],
                        "input_runtime_chars": row["input"]["runtime_chars"],
                        "input_total_chars": row["input"]["total_chars"],
                        "arm": name,
                        "guard_status": arm["status"],
                        "used_llm": bool(arm.get("used_llm")),
                        "summary_calls": int(arm.get("summary_calls", 0)),
                        "fallback_reason": arm.get("compactor_fallback_reason", ""),
                        "runtime_chars": metrics["runtime_chars"],
                        "total_chars": metrics["total_chars"],
                        "runtime_reduction_ratio": metrics["runtime_reduction_ratio"],
                        "total_reduction_ratio": metrics["reduction_ratio"],
                        "core_exact_sections": metrics["core_exact_sections"],
                        "core_tokens_present": metrics["core_tokens_present"],
                        "old_keys_present": metrics["old_keys_present"],
                        "old_keys_expected": metrics["old_keys_expected"],
                        "recent_grounding_exact": metrics["recent_grounding_exact"],
                        "json_blocks_valid": metrics["json_blocks_valid"],
                        "json_blocks_checked": metrics["json_blocks_checked"],
                        "prompt_tokens": usage.get("prompt_tokens", 0),
                        "completion_tokens": usage.get("completion_tokens", 0),
                        "total_tokens": usage.get("total_tokens", 0),
                        "recorded_latency_ms": usage.get("recorded_latency_ms", 0),
                    }
                )
    return path


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.2f}%"


def _mean_range(stats: dict[str, float | int | None]) -> str:
    return (
        f"{stats['mean']:.0f}（{stats['min']:.0f}–{stats['max']:.0f}）"
        if stats["n"]
        else "—"
    )


def write_report(summary: dict[str, Any]) -> Path:
    arms = summary["arms"]
    llm = summary["rolling_llm_calls"]
    dataset = summary["dataset"]
    lines = [
        "# 上下文压缩对照实验 v1",
        "",
        f"生成日期：{summary['summary_generated_at_utc'][:10]}（UTC）。实验目录 `experiments/context_compaction_v1`。",
        "",
        "## 两种机制的关系（阅读结果前）",
        "",
        "产品当前链路是 **先尝试 LLM 滚动压缩，再由确定性压缩兜底**，不是并行，也不是二选一：`PromptAssembler → RollingContextCompactor（LLM）→ ContextGuard（始终检查）→ 仍超预算时 CompactNode → Agent LLM`。",
        "",
        "- **预算内**：LLM 摘要不调用，确定性压缩也不实际改写。",
        "- **超预算且 LLM 成功**：LLM 保留核心段与近期原文并摘要旧内容；若满足预算，Guard 检查通过，`CompactNode` 不再实际压缩。",
        "- **LLM 不可用、预算不足、摘要失败或输入过大**：滚动压缩回退到原始上下文，Guard 随后调用 `CompactNode`，按字符预算与优先级保留完整核心段、近期内容及可安全容纳的 JSON 成员；仍不满足硬上限则明确报上下文上限错误。",
        "",
        "所以下文的“新确定性压缩”是产品已有的 `ContextGuard + CompactNode`，“LLM 滚动压缩”是产品已有的 `RollingContextCompactor`。三臂用于隔离测量，不是生产同时运行的三条路径：`deterministic_guard` 直接调用 Guard（模拟没有 LLM/LLM 失败），`rolling_llm` 按生产顺序先 LLM 再 Guard，`legacy_head_slice` 只是实验对照重建的旧截断策略。",
        "",
        "## 结论（只读本次数据）",
        "",
        f"- 在 **{dataset['cases']} 条合成固定上下文**（moderate {dataset['profiles']['moderate']}、heavy {dataset['profiles']['heavy']}）上，旧头切片在 **{dataset['cases']}/{dataset['cases']}** 条都丢掉必须保留的信息；新确定性压缩在全部 {dataset['cases']} 条保留 7/7 个核心整块、9/9 个核心标记、近期环境定位、4/4 个埋入旧记录键和 3/3 个 JSON 块。",
        f"- 真实项目 LLM 滚动压缩：16 条 moderate 均成功使用模型，每条 2 次、共 {llm['call_count']} 次调用；heavy 的 8 条没有调用模型，因 `summary_input_too_large` 在调用前回退到确定性压缩。两种路径全部 {dataset['cases']} 条仍保留核心信息。",
        "- 字符压缩与信息保留是两件事：旧方法把运行上下文压到约 1k 字符，却丢掉了后置任务约束；新方法把运行上下文保留到约 30.8k（heavy/确定性）或约 2.3–2.7k（moderate/LLM），并在该前提下保留关键信息。新方法的价值是守住任务契约和旧约束，而不是把字符压到最短。",
        "- **成本口径**：旧头切片和确定性压缩不调用模型（本实验模型 token 为 0）；LLM 滚动压缩增加真实摘要调用，不能宣称比旧方法更省 token。它是为了在不丢关键信息的前提下语义化压缩长日志。完整推荐/评审流程、生产提供方成功率、用户满意度均未在本实验测量。",
        "",
        "## 对照结果",
        "",
        "| 臂 | 核心整块逐字保留 | 9个核心标记全在 | 近期环境定位逐字 | 4个旧键全在 | JSON有效/期望 | 摘要调用 | 运行上下文字符均值（范围） | 总提示字符压缩均值 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ARMS:
        arm = arms[name]
        p = arm["preservation"]
        c = arm["characters"]
        lines.append(
            f"| {ARM_LABELS[name]} | {p['all_core_sections_exact_cases']}/{dataset['cases']} | "
            f"{p['all_core_tokens_present_cases']}/{dataset['cases']} | "
            f"{p['recent_grounding_exact_cases']}/{dataset['cases']} | "
            f"{p['all_old_keys_retained_cases']}/{dataset['cases']} | "
            f"{p['json_blocks_valid']}/{p['json_blocks_expected']} | "
            f"{arm['summary_calls']} | {_mean_range(c['runtime_chars'])} | "
            f"{_pct(c['reduction_ratio']['mean'])} |"
        )
    lines += [
        "",
        "> “核心整块”是脚本里7个必须逐字保留的合成段（任务契约、约束、计划、环境定位等）；“旧键”是藏在旧原始记录中的4个唯一值。JSON有效数=成功解析的块数；旧方法每例少了1个晚期JSON块，因此只有48/72个期望块可检查且解析，不是72/72保留。",
        "",
        "### 按长度分档",
        "",
        "| 分档 | 条数 | 臂 | 运行上下文均值（最小–最大） | 总提示字符压缩均值 | 核心整块全保留 | 4旧键全保留 |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for profile, label in (("moderate", "moderate（16条约32.5–35.2k）"), ("heavy", "heavy（8条约73.4k）")):
        for name in ARMS:
            arm = arms[name]["by_profile"][profile]
            lines.append(
                f"| {label if name == 'legacy_head_slice' else ''} | {arm['cases']} | {ARM_LABELS[name]} | "
                f"{_mean_range(arm['runtime_chars'])} | {_pct(arm['reduction_ratio']['mean'])} | "
                f"{arm['all_core_sections_exact_cases']}/{arm['cases']} | "
                f"{arm['all_old_keys_retained_cases']}/{arm['cases']} |"
            )
    usage = llm["usage_total_over_cases"]
    lines += [
        "",
        "总提示字符压缩率按完整渲染提示计（稳定系统前缀+运行上下文+用户包装），不是只拿运行上下文作分母；同时保存了仅运行上下文压缩率。",
        "",
        "## 真实模型调用与降级",
        "",
        f"- 每次调用均记录为成功：{llm['call_status_counts']}；返回所需 `summary/facts/ids_and_values/open_issues` 结构的成功调用 {llm['returned_required_fields_on_success']}/{llm['call_count']}。",
        f"- 调用 {usage['attempted_calls']} 次，供应商尝试 {usage['provider_attempts']} 次，重试 {usage['retries']} 次；prompt {usage['prompt_tokens']:,} tokens，completion {usage['completion_tokens']:,} tokens，合计 **{usage['total_tokens']:,} tokens**。",
        f"- 供应商记录的调用延迟合计 {usage['recorded_latency_ms']/1000:.1f} 秒、单次均值 {llm['per_call']['recorded_latency_ms']['mean']:.0f} ms（最小 {llm['per_call']['recorded_latency_ms']['min']:.0f}、最大 {llm['per_call']['recorded_latency_ms']['max']:.0f} ms）。这是摘要器内部实际调用的 token/延迟统计，不是整套穿搭服务的端到端延迟/成本。",
        "- 8 条 heavy 每条超过允许的摘要输入量（两片），`compactor_fallback_reason=summary_input_too_large`，模型调用 0、消耗 token 0，再由确定性压缩确保内容可用；回退路径没有伪造模型摘要。",
        "",
        "## 如何复现",
        "",
        "```powershell",
        "$env:PYTHONIOENCODING='utf-8'",
        "D:\\anaconda\\envs\\style\\python.exe experiments/context_compaction_v1/scripts/make_context_corpus.py",
        "D:\\anaconda\\envs\\style\\python.exe experiments/context_compaction_v1/scripts/run_context_compaction_experiment.py --workers 4",
        "D:\\anaconda\\envs\\style\\python.exe experiments/context_compaction_v1/scripts/summarize_context_compaction.py",
        "```",
        "",
        "使用工作区 `.env` 中既有 DeepSeek 提供方配置；本实验不调用穿搭生成 API。原始逐例输出在 `artifacts/evaluation/context_compaction_v1/cases/`，汇总数值在 `summary.json`、逐例三臂表在 `per_case.csv`。",
        "",
        "## 限制与不能声称的事",
        "",
        "- 这是 **24条合成、单轮、首次压缩** 的组件级对照，不是真实用户分布或独立盲测集；两组提示长度档位固定，不能据此算线上成功率提升或平均用户成本。",
        "- 保留检查是确定性字符串/结构检查：核心整块逐字在输出、关键标记与旧键存在、JSON可解析。它不能证明模型摘要没有改写语义或加入错误推论；没有语义忠实度人工评分。",
        "- 只使用一个模型提供方和一代提示（deepseek-chat）；没有重复采样方差或置信区间。heavy 的真实LLM摘要路径在当前保护阈值下未覆盖，属于明确降级而非成功概括。",
        "- 非零字符保留不代表完整业务成功。没有运行穿搭推荐、修改、审校或用户评分；“旧方法业务失败率”不能从本实验推出。",
        "",
    ]
    path = OUT / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--normalize-in-place", action="store_true")
    args = parser.parse_args()
    corpus_path = ROOT / "experiments/context_compaction_v1/data/context_corpus.jsonl"
    corpus = [
        json.loads(line)
        for line in corpus_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.normalize_in_place:
        normalized_count = 0
        for source in corpus:
            path = OUT / "cases" / f"{source['case_id']}.json"
            captured = json.loads(path.read_text(encoding="utf-8"))
            normalized_count += int(normalize_case_in_place(path, captured))
        print(f"NORMALIZED_CASES={normalized_count}")
    rows, arms = load_cases(corpus)
    metadata = json.loads((OUT / "run_metadata.json").read_text(encoding="utf-8"))
    summary = build_summary(corpus, rows, arms, metadata)
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    csv_path = write_per_case_csv(corpus, rows, arms)
    report_path = write_report(summary)
    print(f"WROTE summary={OUT / 'summary.json'} csv={csv_path} report={report_path}")
    for name in ARMS:
        arm = summary["arms"][name]
        print(
            name,
            "preserve:",
            arm["preservation"]["all_core_sections_exact_cases"],
            "/",
            len(rows),
            "total_chars_mean:",
            arm["characters"]["total_chars"]["mean"],
            "total_reduction_mean:",
            arm["characters"]["reduction_ratio"]["mean"],
            "calls:",
            arm["summary_calls"],
        )
    print("LLM_USAGE", json.dumps(summary["rolling_llm_calls"]["usage_total_over_cases"], ensure_ascii=False))


if __name__ == "__main__":
    main()
