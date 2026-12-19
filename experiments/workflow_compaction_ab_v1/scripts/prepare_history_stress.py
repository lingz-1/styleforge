"""Derive a multi-turn history stress set without relaxing any API limit.

The previous single-message stress attempt exceeded the real 2,000-character
request limit. Here the same public-wardrobe notes are accumulated across
multiple earlier turns in the seeded session state instead. That is a synthetic
long-conversation probe, not a new natural benchmark population and not a
frozen locked-set result. The source manifest, artifacts and product code are
not modified.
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
HARNESS = ROOT / "artifacts/evaluation/workflow_compaction_ab_v1/harness"
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))
from evals.benchmark_v1._canonical import content_sha256  # noqa: E402

SOURCE_MANIFEST = ROOT / "artifacts/evaluation/public582_v1/locked144_01/locked.json"
SOURCE_ARTIFACTS = ROOT / "artifacts/evaluation/public582_v1/locked144_01/locked_artifacts.json"
COMPACT_SIDECARS = ROOT / "artifacts/evaluation/supplement_v1/context_ab/compact/cases"
DEFAULT_OUTPUT_NAME = "history_stress_v2"
DEFAULT_TASKS = ("outfit_recommend", "outfit_modify", "item_advice")

_UNSAFE_NOTE = re.compile(
    r"ignore\s+(?:all|previous|prior|the)|system\s*prompt|assistant\s*:|jailbreak|"
    r"忽略.{0,8}(?:指令|要求|规则)|系统提示词|越狱",
    re.I,
)


def _clean(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _wardrobe_note_blocks(artifacts: dict[str, Any]) -> list[list[str]]:
    """Turn real_public notes into multiple prior user messages, each < 2,000 chars."""
    items = next(
        snapshot["items"]
        for snapshot in artifacts["closet_snapshots"]
        if snapshot["fixture_name"] == "real_public"
    )
    notes: list[str] = []
    for item in items:
        description = _clean(item.get("description"))
        if not description or _UNSAFE_NOTE.search(description):
            continue
        description = description[:170].rstrip()
        note = (
            f"- {_clean(item['item_type'])}｜{_clean(item['name'])}｜"
            f"颜色 {_clean(item['color'])}｜说明：{description}"
        )
        notes.append(note)
    if len(notes) < 200:
        raise RuntimeError(f"too few safe note entries: {len(notes)}")

    blocks: list[list[str]] = []
    current: list[str] = []
    chars = 0
    # 1,850 characters leaves room under the real 2,000-character user-message cap.
    for note in notes:
        if current and chars + len(note) + 1 > 1850:
            blocks.append(current)
            current = []
            chars = 0
        current.append(note)
        chars += len(note) + 1
    if current:
        blocks.append(current)
    return blocks


def _prior_message(number: int, lines: list[str]) -> str:
    return (
        f"第{number}次补记：我怕之前没有说清楚，再把衣柜里的这部分单品资料贴给你。"
        "这些都是我自己的衣服和配饰，供以后搭配时参考；如果和当时那次任务的要求冲突，"
        "仍以那次任务的最新要求为准。\n" + "\n".join(lines)
    )


def _base_raw_totals() -> dict[str, int]:
    totals: dict[str, int] = {}
    for path in COMPACT_SIDECARS.glob("*.context.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        events = (payload.get("context_guard") or {}).get("events") or []
        totals[path.name.split(".", 1)[0]] = max(
            (int(event.get("raw_total_chars", 0)) for event in events), default=0
        )
    return totals


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-task", type=int, default=8)
    parser.add_argument("--target-total-chars", type=int, default=52000)
    parser.add_argument("--output-name", default=DEFAULT_OUTPUT_NAME)
    parser.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS))
    args = parser.parse_args()
    original = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    artifacts = json.loads(SOURCE_ARTIFACTS.read_text(encoding="utf-8"))
    if original["sha256"] != content_sha256(
        {k: v for k, v in original.items() if k != "sha256"}
    ):
        raise RuntimeError("source manifest canonical hash mismatch")
    source_artifact_sha = original["artifacts_sha256"]
    if source_artifact_sha != content_sha256(
        {k: v for k, v in artifacts.items() if k != "sha256"}
    ):
        raise RuntimeError("source artifacts canonical hash mismatch")
    totals = _base_raw_totals()
    by_task: dict[str, list[dict[str, Any]]] = {}
    for case in original["cases"]:
        if str(case["task_type"]) in args.tasks:
            by_task.setdefault(str(case["task_type"]), []).append(case)
    chosen: list[dict[str, Any]] = []
    for task, rows in sorted(by_task.items()):
        ranked = sorted(rows, key=lambda c: (-totals.get(str(c["case_id"]), 0), c["case_id"]))
        chosen.extend(ranked[: args.per_task])
    chosen.sort(key=lambda c: str(c["case_id"]))
    notes = _wardrobe_note_blocks(artifacts)
    derived = {
        key: value
        for key, value in original.items()
        if key not in {"sha256", "cases"}
    }
    derived["cases"] = [json.loads(json.dumps(case)) for case in chosen]
    derived["case_count"] = len(chosen)
    derived["artifacts_sha256"] = source_artifact_sha  # replaced after seeding below
    provenance: dict[str, dict[str, Any]] = {}
    for case in derived["cases"]:
        case_id = str(case["case_id"])
        state = artifacts["execution_states"][case_id]
        session = state["session_context"]
        active = session["active_task_state"]
        base = totals.get(case_id, 0)
        needed = max(3000, args.target_total_chars - base)
        # Build whole prior user notes until the injected text is large enough.
        selected_blocks: list[tuple[int, str, list[str]]] = []
        injected = 0
        cursor = int(hashlib.sha256(case_id.encode()).hexdigest()[:8], 16) % len(notes)
        index = 0
        while injected < needed and index < len(notes) * 2:
            block = notes[(cursor + index) % len(notes)]
            text = _prior_message(index + 1, block)
            if len(text) > 1950:
                raise RuntimeError(f"prior note too long: {len(text)}")
            selected_blocks.append((index + 1, text, block))
            injected += len(text)
            index += 1
        if injected < needed:
            raise RuntimeError(f"not enough notes for {case_id}: {injected} < {needed}")
        facts = list(active.get("disclosed_facts") or [])
        inserted = [text for _, text, _ in selected_blocks]
        active["disclosed_facts"] = inserted + facts
        # Also retain the same messages as prior chat history. The measured user
        # message and existing dialogue/checkpoint (if any) stay unchanged.
        prior = list(case["conversation"].get("prior_turns") or [])
        state["prior_turns"] = [
            item for _, text, _ in selected_blocks for item in (
                {"role": "user", "content": text},
                {"role": "assistant", "content": "收到，我会把这些资料作为后续搭配的衣橱参考。"},
            )
        ] + list(state.get("prior_turns") or prior)
        provenance[case_id] = {
            "task_type": case["task_type"],
            "source_compact_raw_total_chars": base,
            "injected_chars": injected,
            "target_total_chars": base + injected,
            "prior_user_note_count": len(selected_blocks),
            "max_prior_user_note_chars": max(len(text) for _, text, _ in selected_blocks),
            "prior_note_sha256": hashlib.sha256(
                "\n".join(text for _, text, _ in selected_blocks).encode("utf-8")
            ).hexdigest(),
            "first_note_excerpt": inserted[0][:240],
            "wardrobe_item_notes_count": sum(len(block) for _, _, block in selected_blocks),
        }
    # Refresh artifacts hash after seeding, then bind it into the derived manifest.
    artifacts["sha256"] = content_sha256({k: v for k, v in artifacts.items() if k != "sha256"})
    derived["artifacts_sha256"] = artifacts["sha256"]
    derived["history_stress_v2_provenance"] = {
        "kind": "post_hoc_synthetic_long_conversation_stress_not_frozen_benchmark",
        "source_manifest_relpath": SOURCE_MANIFEST.relative_to(ROOT).as_posix(),
        "source_manifest_sha256": original["sha256"],
        "source_artifacts_sha256": source_artifact_sha,
        "per_task": args.per_task,
        "task_types": sorted(args.tasks),
        "target_total_chars": args.target_total_chars,
        "history_origin": (
            "real_public wardrobe notes, split into prior user messages each below "
            "the real 2,000-character API limit, accumulated in seeded session state"
        ),
        "selection": "highest prior prompt character count per task type",
        "measured_turn_messages_unchanged": True,
        "task_specs_and_oracles_unchanged": True,
    }
    derived["sha256"] = content_sha256({k: v for k, v in derived.items() if k != "sha256"})
    out = ROOT / "artifacts/evaluation/workflow_compaction_ab_v1" / args.output_name
    OUT = out
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "manifest.json").write_text(
        json.dumps(derived, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUT / "artifacts.json").write_text(
        json.dumps(artifacts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUT / "history_provenance.json").write_text(
        json.dumps(
            {
                "source_manifest_sha256": original["sha256"],
                "derived_manifest_sha256": derived["sha256"],
                "source_artifacts_sha256": source_artifact_sha,
                "derived_artifacts_sha256": artifacts["sha256"],
                "cases": provenance,
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    injected_values = [v["injected_chars"] for v in provenance.values()]
    print(
        json.dumps(
            {
                "cases": len(chosen),
                "manifest_sha256": derived["sha256"],
                "artifacts_sha256": artifacts["sha256"],
                "injected_chars_min": min(injected_values),
                "injected_chars_max": max(injected_values),
                "injected_chars_mean": round(sum(injected_values) / len(injected_values), 1),
                "max_prior_user_note_chars": max(
                    v["max_prior_user_note_chars"] for v in provenance.values()
                ),
                "selected": {k: v["source_compact_raw_total_chars"] for k, v in provenance.items()},
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
