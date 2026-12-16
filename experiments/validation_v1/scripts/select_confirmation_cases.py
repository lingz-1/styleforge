"""Preregistered small stratified subset for a post-change confirmation run.

All cases were already used in earlier research. This is not a fresh test set.
The seed and quotas below are fixed before running either arm or the Judge.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "artifacts/evaluation/public582_v1/locked144_01/locked.json"
OUTPUT = ROOT / "experiments/validation_v1/data/confirmation_sample.json"
SEED = 20261217
QUOTAS = {
    "outfit_recommend": 10,
    "outfit_modify": 7,
    "item_advice": 4,
    "style_advice": 1,
    "wardrobe_compatibility": 1,
    "wardrobe_gap": 1,
}


def main() -> None:
    raw = SOURCE.read_bytes()
    manifest = json.loads(raw.decode("utf-8"))
    by_type: dict[str, list[str]] = {}
    for case in manifest["cases"]:
        by_type.setdefault(case["task_type"], []).append(case["case_id"])
    rng = random.Random(SEED)
    selected: list[str] = []
    for task_type in sorted(QUOTAS):
        pool = sorted(by_type.get(task_type, []))
        quota = QUOTAS[task_type]
        if len(pool) < quota:
            raise RuntimeError(f"not enough cases for {task_type}")
        selected.extend(rng.sample(pool, quota))
    if len(selected) != 24 or len(set(selected)) != 24:
        raise RuntimeError("sample size or uniqueness check failed")
    result = {
        "schema_version": "validation_confirmation_sample_v1",
        "seed": SEED,
        "selection": "deterministic stratified random sample without replacement; quotas fixed before runs",
        "source_manifest": "artifacts/evaluation/public582_v1/locked144_01/locked.json",
        "source_manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "quotas": QUOTAS,
        "selected_case_ids": selected,
        "selected_count": len(selected),
        "caveat": (
            "These are previously used locked cases, not an unseen test set. This small run checks "
            "post-change behavior on the current commit and must not replace the formal 144-case report."
        ),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
