"""Aggregate frozen paired outcomes; no model or network calls."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Any, Callable

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
CORPUS = ROOT / "experiments/no_compaction_ab_v1/data/holdout_corpus.jsonl"
RESULTS = ROOT / "artifacts/evaluation/no_compaction_ab_v1/cases"
OUTPUT = ROOT / "artifacts/evaluation/no_compaction_ab_v1"
BOOT_REPS = 20000
BOOT_SEED = 20261219
ARMS = ("baseline_no_compression", "treatment_production")


def quantile(values: list[float], q: float) -> float | None:
    return float(np.quantile(values, q)) if values else None


def mcnemar_exact(base_only: int, treat_only: int) -> float:
    n = base_only + treat_only
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(base_only, treat_only) + 1)) / (2**n)
    return min(1.0, 2 * tail)


def paired_ci(base: list[float], treat: list[float]) -> tuple[float, float, float]:
    b = np.asarray(base, dtype=float)
    t = np.asarray(treat, dtype=float)
    rng = np.random.default_rng(BOOT_SEED)
    diffs = np.empty(BOOT_REPS)
    for i in range(BOOT_REPS):
        idx = rng.integers(0, len(b), len(b))
        diffs[i] = (t[idx] - b[idx]).mean()
    point = float((t - b).mean())
    return point, float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))


def describe(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    out: dict[str, Any] = {"n": n, "arms": {}}
    for arm in ARMS:
        a = [r["arms"][arm] for r in rows]
        final_total = [x["usage"]["total_tokens"] for x in a]
        req_total = [x["total_request_tokens"] for x in a]
        prompts = [x["usage"]["prompt_tokens"] for x in a]
        completions = [x["usage"]["completion_tokens"] for x in a]
        latencies = [x["usage"]["recorded_latency_ms"] for x in a]
        total_latencies = [
            x.get("total_request_usage", x["usage"])["recorded_latency_ms"] for x in a
        ]
        wall_times = [x["wall_ms"] for x in a]
        out["arms"][arm] = {
            "strict_success": sum(x["grade"]["strict_success"] for x in a),
            "strict_success_rate": sum(x["grade"]["strict_success"] for x in a) / n,
            "fields_correct": sum(x["grade"]["fields_correct"] for x in a),
            "fields_total": sum(x["grade"]["fields_total"] for x in a),
            "api_or_parse_failures": sum(x["status"] != "ok" for x in a),
            "final_prompt_tokens": sum(prompts),
            "final_completion_tokens": sum(completions),
            "final_total_tokens": sum(final_total),
            "total_request_tokens": sum(req_total),
            "total_request_tokens_mean": mean(req_total),
            "total_request_tokens_median": median(req_total),
            "total_request_tokens_min": min(req_total),
            "total_request_tokens_max": max(req_total),
            "recorded_latency_ms_sum": sum(latencies),
            "recorded_latency_ms_mean": mean(latencies),
            "total_request_recorded_latency_ms_sum": sum(total_latencies),
            "total_request_recorded_latency_ms_mean": mean(total_latencies),
            "final_answer_wall_ms_sum": sum(wall_times),
            "compaction_wall_ms_sum": sum(x.get("compaction_wall_ms") or 0 for x in a),
        }
    b = [r["arms"]["baseline_no_compression"] for r in rows]
    t = [r["arms"]["treatment_production"] for r in rows]
    both = sum(x["grade"]["strict_success"] and y["grade"]["strict_success"] for x, y in zip(b, t))
    base_only = sum(x["grade"]["strict_success"] and not y["grade"]["strict_success"] for x, y in zip(b, t))
    treat_only = sum(not x["grade"]["strict_success"] and y["grade"]["strict_success"] for x, y in zip(b, t))
    neither = n - both - base_only - treat_only
    diff, lo, hi = paired_ci(
        [float(x["grade"]["strict_success"]) for x in b],
        [float(y["grade"]["strict_success"]) for y in t],
    )
    out["paired_success"] = {
        "both_success": both, "baseline_only": base_only, "treatment_only": treat_only,
        "both_fail": neither, "difference_treatment_minus_baseline": diff,
        "bootstrap_ci95": [lo, hi], "mcnemar_exact_two_sided_p": mcnemar_exact(base_only, treat_only),
        "noninferiority_margin": -0.10,
        "noninferiority_established": hi >= 0 and lo >= -0.10 and n == 80,
    }
    base_tok = [x["total_request_tokens"] for x in b]
    treat_tok = [x["total_request_tokens"] for x in t]
    token_diff, tok_lo, tok_hi = paired_ci(base_tok, treat_tok)
    out["paired_request_tokens"] = {
        "difference_treatment_minus_baseline": token_diff,
        "bootstrap_ci95": [tok_lo, tok_hi],
        "relative_change": token_diff / mean(base_tok),
        "relative_reduction": -token_diff / mean(base_tok),
    }
    out["budget_exceeded_before_compression"] = sum(
        r["input"]["total_chars"] > 40000 for r in rows
    )
    out["compaction"] = {
        "attempted": sum(bool(x.get("compactor_attempted")) for x in t),
        "used_llm": sum(bool(x.get("compactor_used_llm")) for x in t),
        "fallback_reasons": {
            str(k): sum(x.get("compactor_fallback_reason") == k for x in t)
            for k in sorted({x.get("compactor_fallback_reason") for x in t}, key=str)
        },
        "guard_statuses": {
            str(k): sum(x.get("guard_status") == k for x in t)
            for k in sorted({x.get("guard_status") for x in t}, key=str)
        },
        "guard_reclaimed_chars_sum": sum(x.get("guard_reclaimed_chars") or 0 for x in t),
        "summary_calls": sum(x.get("summary_calls") or 0 for x in t),
        "summary_prompt_tokens": sum(x["summary_usage"]["prompt_tokens"] for x in t),
        "summary_completion_tokens": sum(x["summary_usage"]["completion_tokens"] for x in t),
        "summary_total_tokens": sum(x["summary_usage"]["total_tokens"] for x in t),
        "summary_failed_calls": sum(x["summary_usage"]["failed_calls"] for x in t),
        "cases_final_context_chars": sum(x.get("final_context_chars") or 0 for x in t),
    }
    out["input_chars_mean"] = mean(r["input"]["total_chars"] for r in rows)
    return out


def main() -> None:
    cases = [json.loads(line) for line in CORPUS.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [json.loads((RESULTS / f"{c['case_id']}.json").read_text(encoding="utf-8")) for c in cases]
    assert len(rows) == 80 and len({r["case_id"] for r in rows}) == 80
    summary: dict[str, Any] = {
        "experiment": "no_compaction_ab_v1",
        "interpretation": "Single-LLM context-retention answer; not full outfit workflow or official benchmark strict success.",
        "arms": list(ARMS), "bootstrap_reps": BOOT_REPS, "bootstrap_seed": BOOT_SEED,
        "all": describe(rows),
        "moderate": describe([r for r in rows if r["profile"] == "moderate"]),
        "heavy": describe([r for r in rows if r["profile"] == "heavy"]),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
