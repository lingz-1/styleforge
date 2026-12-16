"""Paired context-compression ablation (#6).

Control: current product code and model. Treatment variable: only the wardrobe
material rendered into the prompt.
  * full      = old full wardrobe JSON dump + old `衣橱摘要：<json>` rendering
  * compact   = current request-aware wardrobe capability index + candidate slate

Uses the frozen public582 locked144 inputs and the same Blind Judge as the
formal run. This is a post-hoc diagnostic on an already-seen split, NOT a new
unseen/confirmatory benchmark. Every worker writes each case durably so the run
is resumable. No product code is modified; attribution is via process-local
monkeypatch.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "apps" / "api")]

from evals.benchmark_v1.pilot import run_pilot as pilot  # noqa: E402
from evals.benchmark_v1.pilot.merge_execution_reports import merge_reports  # noqa: E402
from evals.benchmark_v1.pilot.run_blind_judge import execute as judge_execute  # noqa: E402
from evals.benchmark_v1.pilot.judge_evidence import PROFILE  # noqa: E402
from evals.benchmark_v1._canonical import content_sha256  # noqa: E402

BASE = ROOT / "artifacts/evaluation/public582_v1"
MANIFEST = BASE / "locked144_01/locked.json"
ARTIFACTS = BASE / "locked144_01/locked_artifacts.json"
VISION = ROOT / "artifacts/evaluation/public/public_wardrobe_vision.json"
OUT = ROOT / "artifacts/evaluation/supplement_v1/context_ab"
SEED = 20261216

_PATCHED = False
_CURRENT = {"arm": "compact"}
_EVENTS: list[dict] = []
_SUMMARIES: list[int] = []
_FORMATS: list[int] = []
_ORIGINAL_SUMMARY = None
_ORIGINAL_FORMAT = None


def _legacy_summary(items: list) -> dict:
    """Verbatim behaviour of environment._wardrobe_summary at 4524afc^."""
    by_slot: dict[str, list] = {}
    for item in items:
        slot = item.item_type or "other"
        by_slot.setdefault(slot, []).append(item)
    summary: dict = {}
    for slot, slot_items in sorted(by_slot.items()):
        ordered = sorted(slot_items, key=lambda item: item.item_id)
        summary[slot] = {
            "count": len(ordered),
            "sample_colors": sorted({item.color for item in ordered if item.color})[:8],
            "items": [
                {
                    "id": item.item_id,
                    "name": item.name or "",
                    "type": item.item_type or "",
                    "color": item.color or "",
                }
                for item in ordered
            ],
        }
    return summary


def _install_patches() -> None:
    global _PATCHED, _ORIGINAL_SUMMARY, _ORIGINAL_FORMAT
    if _PATCHED:
        return
    from styleforge.agentic import environment as env_module
    from styleforge.agentic.context import prompt_assembler as pa_module
    from styleforge.agentic.context import guard as guard_module
    from styleforge.agentic.context.guard import ContextGuard

    _ORIGINAL_SUMMARY = env_module._wardrobe_summary
    _ORIGINAL_FORMAT = pa_module.format_wardrobe_index

    def summary_dispatch(items: list, request: str = "") -> dict:
        if _CURRENT["arm"] == "full":
            result = _legacy_summary(items)
        else:
            result = _ORIGINAL_SUMMARY(items, request=request)
        _SUMMARIES.append(len(json.dumps(result, ensure_ascii=False)))
        return result

    def format_dispatch(summary: dict) -> str:
        if _CURRENT["arm"] == "full":
            text = "衣橱摘要：" + json.dumps(summary, ensure_ascii=False)
        else:
            text = _ORIGINAL_FORMAT(summary)
        _FORMATS.append(len(text))
        return text

    env_module._wardrobe_summary = summary_dispatch
    pa_module.format_wardrobe_index = format_dispatch

    original_check = ContextGuard.check

    def checked(self, bundle):
        raw_total = guard_module._total_chars(bundle)
        raw_runtime = len(bundle.runtime_context)
        result = original_check(self, bundle)
        kept_total = guard_module._total_chars(result.bundle) if result.bundle is not None else None
        kept_runtime = len(result.bundle.runtime_context) if result.bundle is not None else None
        _EVENTS.append(
            {
                "raw_total_chars": raw_total,
                "kept_total_chars": kept_total,
                "raw_runtime_chars": raw_runtime,
                "kept_runtime_chars": kept_runtime,
                "status": result.status,
                "reclaimed_chars": result.reclaimed_chars,
                "char_budget": self.char_budget,
                "hard_limit": self.hard_limit,
            }
        )
        return result

    ContextGuard.check = checked
    _PATCHED = True


def task(args: tuple[str, str]) -> dict:
    arm, case_id = args
    work = OUT / arm / "cases"
    work.mkdir(parents=True, exist_ok=True)
    report_path = work / f"{case_id}.json"
    context_path = work / f"{case_id}.context.json"
    if report_path.exists():
        old = json.loads(report_path.read_text(encoding="utf-8"))
        if (old.get("results") and old["results"][0].get("execution_status") == "completed"
                and context_path.exists()):
            return {"arm": arm, "case_id": case_id, "cache": True, "status": "completed"}

    _install_patches()
    _CURRENT["arm"] = arm
    _EVENTS.clear(); _SUMMARIES.clear(); _FORMATS.clear()
    started = time.perf_counter()
    error = ""
    try:
        report = pilot.execute(
            [case_id], output=report_path, manifest_path=MANIFEST,
            artifacts_path=ARTIFACTS, vision_cache=VISION,
        )
        status = report["results"][0].get("execution_status", "error")
    except Exception as exc:
        error = type(exc).__name__ + ": " + str(exc)[:500]
        traceback.print_exc()
        status = "error"
    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    sidecar = {
        "schema_version": "styleforge.supplement.context-ab-sidecar.v1",
        "arm": arm, "case_id": case_id,
        "patch": "full=4524afc^ full wardrobe JSON; compact=current request-aware index",
        "context_guard": {
            "calls": len(_EVENTS),
            "truncated_calls": sum(e["status"] == "over_budget" for e in _EVENTS),
            "events": list(_EVENTS),
        },
        "wardrobe": {
            "summary_calls": len(_SUMMARIES),
            "summary_json_chars": _SUMMARIES,
            "formatted_chars": _FORMATS,
        },
        "worker_wall_ms_including_seeding": elapsed_ms,
        "error": error,
    }
    context_path.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if report_path.exists():
        final = json.loads(report_path.read_text(encoding="utf-8"))
        sha = final.get("sha256")
    else:
        sha = None
    return {"arm": arm, "case_id": case_id, "cache": False, "status": status,
            "elapsed_s": elapsed_ms / 1000, "sha256": sha}


def _locked_ids() -> list[str]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return [case["case_id"] for case in manifest["cases"]]


def _merge_arm(arm: str, ids: list[str]) -> dict:
    reports = []
    for case_id in ids:
        path = OUT / arm / "cases" / f"{case_id}.json"
        if path.exists():
            reports.append(json.loads(path.read_text(encoding="utf-8")))
    merged = merge_reports(reports)
    merged["supplement_protocol"] = {
        "arm": arm, "seed": SEED, "locked_case_ids": ids,
        "status": "post_hoc_context_compression_ablation_not_new_formal_evidence",
        "manifest_path": MANIFEST.relative_to(ROOT).as_posix(),
    }
    dest = OUT / arm / "execution.json"
    # merge_reports() stamps created_at at call time. Re-merging the same
    # immutable per-case reports must not change the execution hash: judge
    # reports bind to it. Preserve the prior envelope timestamp when the
    # actual content is unchanged.
    if dest.exists():
        previous = json.loads(dest.read_text(encoding="utf-8"))
        volatile = ("created_at", "sha256")
        if ({k: v for k, v in previous.items() if k not in volatile}
                == {k: v for k, v in merged.items() if k not in volatile}):
            merged["created_at"] = previous.get("created_at")
    # merge_reports() already attached a hash of its own payload. Replace it
    # rather than hashing a body that still embeds the old digest.
    merged.pop("sha256", None)
    merged["sha256"] = content_sha256(merged)
    dest.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return merged


def run_execute(arms: list[str], ids: list[str], shard_count: int = 1, shard_index: int = 0) -> list[dict]:
    tasks = [(arm, key) for key in ids for arm in arms]
    # Interleave arms: deterministic shuffle over paired tasks and one shared
    # pool. Every worker switches arm per task via the dispatch function above.
    random.Random(SEED).shuffle(tasks)
    # This workspace's Windows sandbox denies multiprocessing pipes. Run one
    # sequential shard per OS process; the outer harness starts several.
    mine = tasks[shard_index::shard_count]
    done = []
    for number, item in enumerate(mine, 1):
        try:
            result = task(item)
        except Exception as exc:
            result = {"arm": item[0], "case_id": item[1], "status": "worker_error", "error": str(exc)[:400]}
        done.append(result)
        if number % 5 == 0 or result.get("status") not in ("completed",):
            print(json.dumps({"done": number, "total": len(mine), "shard": shard_index, **result}, ensure_ascii=False), flush=True)
    return done


def run_judge(arm: str, ids: list[str]) -> dict:
    report = _merge_arm(arm, ids)
    output = OUT / arm / "judge.json"
    existing = []
    if output.exists():
        old = json.loads(output.read_text(encoding="utf-8"))
        # judge_execute() validates every cached result's protocol and input
        # fingerprint against the current report before reusing it. Reusing
        # valid completed calls across a changed report envelope (for example
        # after repairing the deterministic merge above) avoids re-billing.
        existing = [r for r in old.get("results", []) if r.get("status") == "completed"]
    judged = judge_execute(report, output=output, manifest_path=MANIFEST, artifacts_path=ARTIFACTS,
                           existing_results=existing, evidence_profile=PROFILE)
    return {"arm": arm, "completed": judged["completed_case_count"], "errors": judged["error_case_count"], "sha256": judged["sha256"]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["execute", "judge", "merge", "both"], default="both")
    parser.add_argument("--arms", default="full,compact")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--case-ids", default="", help="comma-separated smoke subset; default all locked144")
    args = parser.parse_args()
    ids = [x for x in args.case_ids.split(",") if x] or _locked_ids()
    arms = [x for x in args.arms.split(",") if x]
    if args.stage in ("execute", "both"):
        done = run_execute(arms, ids, args.shard_count, args.shard_index)
        for arm in arms:
            rows = [d for d in done if d.get("arm") == arm]
            print("EXECUTE_DONE", arm, {k: sum(d.get("status") == k for d in rows) for k in ("completed", "error", "worker_error")}, flush=True)
    if args.stage in ("merge", "both"):
        # Only complete full corpus by default; smoke subsets are not merged
        # into the declared execution because merge requires selected fields.
        for arm in arms:
            merged = _merge_arm(arm, ids)
            print("MERGED", arm, merged["completed_case_count"], merged["execution_error_count"], merged["sha256"], flush=True)
    if args.stage in ("judge", "both"):
        for arm in arms:
            print("JUDGE_DONE", json.dumps(run_judge(arm, ids), ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
