"""Build a derived, auditable long-context stress set for the workflow A/B.

The original frozen locked144 cases and artifacts are never edited. Each case
gets the same kind of user-supplied wardrobe notes appended to its initial
message. Notes contain real garments from the public fixture; no new task
constraint or instruction is added. This is a post-hoc stress probe, not a
frozen benchmark score.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
HARNESS = ROOT / "artifacts" / "evaluation" / "workflow_compaction_ab_v1" / "harness"
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))
from evals.benchmark_v1._canonical import content_sha256  # noqa: E402

SOURCE_MANIFEST = ROOT / "artifacts/evaluation/public582_v1/locked144_01/locked.json"
SOURCE_ARTIFACTS = ROOT / "artifacts/evaluation/public582_v1/locked144_01/locked_artifacts.json"
COMPACT_SIDECARS = ROOT / "artifacts/evaluation/supplement_v1/context_ab/compact/cases"
OUT = ROOT / "artifacts/evaluation/workflow_compaction_ab_v1/stress_v1"
TARGET_CHARS = 42500
PREFIX = "\n\n【我的衣橱补充笔记｜仅供本次搭配参考】\n"
INTRO = "下面是我整理的一些自己衣柜里的单品资料，供你参考。如果与上面的要求不一致，仍以上面的要求为准。\n"
FOOTER = "\n以上只是补充资料，请仍按上面的要求完成本次任务。"
_UNSAFE_NOTE = re.compile(
    r"ignore\s+(?:all|previous|prior|the)|system\s*prompt|assistant\s*:|jailbreak|"
    r"忽略.{0,8}(?:指令|要求|规则)|系统提示词|越狱",
    re.I,
)


def _baseline_totals() -> dict[str, int]:
    totals: dict[str, int] = {}
    for path in COMPACT_SIDECARS.glob("*.context.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        events = (payload.get("context_guard") or {}).get("events") or []
        totals[path.name.split(".", 1)[0]] = max(
            (int(event.get("raw_total_chars", 0)) for event in events), default=0
        )
    return totals


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _wardrobe_notes(artifacts: dict[str, Any]) -> list[tuple[str, str]]:
    items = next(
        snapshot["items"]
        for snapshot in artifacts["closet_snapshots"]
        if snapshot["fixture_name"] == "real_public"
    )
    notes: list[tuple[str, str]] = []
    for item in items:
        description = _clean(item.get("description"))
        if not description or _UNSAFE_NOTE.search(description):
            continue
        description = description[:190].rstrip()
        if description[-1:] not in "。.!?！？":
            description += "…"
        note = (
            f"- {_clean(item['item_type'])}｜{_clean(item['name'])}｜"
            f"颜色 {_clean(item['color'])}｜说明摘录：{description}"
        )
        notes.append((str(item["item_key"]), note))
    if len(notes) < 200:
        raise RuntimeError(f"too few safe note entries: {len(notes)}")
    return notes


def _appendix(case_id: str, notes: list[tuple[str, str]], target: int) -> tuple[str, list[str]]:
    # Stable per-case shuffle avoids always taking the same bag/shoes prefix.
    ordered = sorted(
        notes,
        key=lambda entry: hashlib.sha256(f"{case_id}:{entry[0]}".encode()).digest(),
    )
    lines: list[str] = []
    item_ids: list[str] = []
    length = len(PREFIX) + len(INTRO)
    for key, note in ordered:
        if length + len(note) + 1 > target:
            break
        lines.append(note)
        item_ids.append(key)
        length += len(note) + 1
    text = PREFIX + INTRO + "\n".join(lines) + FOOTER
    if item_ids and len(text) < target - 250:
        # A final line can be long; this only warns, it never changes scoring.
        print(f"note: {case_id} stops at {len(text)} below target {target}")
    return text, item_ids


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-chars", type=int, default=TARGET_CHARS)
    args = parser.parse_args()
    original = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    artifacts = json.loads(SOURCE_ARTIFACTS.read_text(encoding="utf-8"))
    totals = _baseline_totals()
    notes = _wardrobe_notes(artifacts)
    original_sha = original.get("sha256")
    if original_sha != content_sha256({key: value for key, value in original.items() if key != "sha256"}):
        raise RuntimeError("source manifest canonical hash mismatch")
    # Four source cases never reached ContextGuard in the compact sidecars
    # (deterministic/no-runtime paths). We cannot size their append from a
    # measured base, so exclude them rather than invent a baseline length.
    excluded = [str(case["case_id"]) for case in original["cases"] if not totals.get(str(case["case_id"]))]
    derived = {
        key: value
        for key, value in original.items()
        if key not in {"sha256", "cases"}
    }
    derived["cases"] = [
        json.loads(json.dumps(case))
        for case in original["cases"]
        if totals.get(str(case["case_id"]))
    ]
    provenance: dict[str, dict[str, Any]] = {}
    for case in derived["cases"]:
        case_id = str(case["case_id"])
        base_total = totals.get(case_id, 0)
        target = max(2000, args.target_chars - base_total)
        appendix, item_ids = _appendix(case_id, notes, target)
        conversation = case["conversation"]
        conversation["initial_user_message"] = (
            str(conversation["initial_user_message"]) + appendix
        )
        provenance[case_id] = {
            "source_base_total_chars": base_total,
            "append_chars": len(appendix),
            "target_total_chars": base_total + len(appendix),
            "append_sha256": hashlib.sha256(appendix.encode("utf-8")).hexdigest(),
            "item_keys": item_ids,
            "appendix": appendix,
        }
    derived["stress_v1_provenance"] = {
        "kind": "post_hoc_derived_long_context_stress_not_frozen_benchmark",
        "source_manifest_relpath": SOURCE_MANIFEST.relative_to(ROOT).as_posix(),
        "source_manifest_sha256": original_sha,
        "target_total_chars": args.target_chars,
        "notes_origin": "real_public fixture item fields; descriptions capped at 190 chars",
        "excluded_source_case_ids_without_guard_measurement": excluded,
        "constraints": (conversation.get("initial_user_message") and "No new task constraint was added."),
    }
    derived["sha256"] = content_sha256(derived)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "manifest.json").write_text(
        json.dumps(derived, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUT / "append_provenance.json").write_text(
        json.dumps(
            {"source_manifest_sha256": original_sha, "cases": provenance},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    lengths = [p["append_chars"] for p in provenance.values()]
    print(
        json.dumps(
            {
                "cases": len(derived["cases"]),
                "manifest_sha256": derived["sha256"],
                "append_chars_min": min(lengths),
                "append_chars_max": max(lengths),
                "append_chars_mean": round(sum(lengths) / len(lengths), 1),
                "manifest": str(OUT / "manifest.json"),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
