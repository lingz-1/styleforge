"""Validate Codex vision batches and build resumable supplement/hybrid caches."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
API_ROOT = ROOT / "apps/api"
for value in (ROOT, API_ROOT):
    if str(value) not in sys.path:
        sys.path.insert(0, str(value))

from evals.p_outfit_vision import SCHEMA_VERSION  # noqa: E402
from styleforge.common.files import write_json_atomic  # noqa: E402
from styleforge.pipelines.enrich_catalog_vision import target_hash  # noqa: E402
from styleforge.vision.clothing_analysis import (  # noqa: E402
    AI_TYPES,
    COLLARS,
    COLORS,
    MATERIALS,
    NECKLINES,
    PATTERNS,
    SLEEVE_LENGTHS,
    attributes_to_dict,
    parse_attributes,
)


WORK_DIR = ROOT / "artifacts/evaluation/codex_vision_full387"
MANIFEST_PATH = WORK_DIR / "work_manifest.json"
PREDICTIONS_DIR = WORK_DIR / "predictions"
LEGACY_CACHE = ROOT / "artifacts/evaluation/v3/p_outfit_vision_attributes_complete.json"
SUPPLEMENT_CACHE = ROOT / "artifacts/evaluation/v3/p_outfit_vision_attributes_codex387.json"
HYBRID_CACHE = ROOT / "artifacts/evaluation/v3/p_outfit_vision_attributes_hybrid570.json"
MODEL = "gpt-6.1-sol"
PROMPT_VERSION = "codex-calibrated-objective-v1"


def _validate(raw: dict, code: str) -> None:
    checks = {
        "raw_vision_type": AI_TYPES,
        "primary_color": COLORS,
        "pattern": PATTERNS,
        "material": ["", *MATERIALS],
        "neckline": ["", *NECKLINES],
        "collar": ["", *COLLARS],
        "sleeve_length": ["", *SLEEVE_LENGTHS],
    }
    for field, allowed in checks.items():
        value = str(raw.get(field) or "")
        if value not in allowed:
            raise ValueError(f"{code} has invalid {field}: {value!r}")
    colors = raw.get("colors") or []
    if not isinstance(colors, list) or any(str(value) not in COLORS for value in colors):
        raise ValueError(f"{code} has invalid colors")
    if not str(raw.get("description") or "").strip():
        raise ValueError(f"{code} has no description")


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest_by_code = {item["code"]: item for item in manifest["items"]}
    predictions: dict[str, dict] = {}
    completed_batches = []
    for path in sorted(PREDICTIONS_DIR.glob("batch_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        batch = int(payload["batch"])
        expected = {
            item["code"] for item in manifest["items"] if int(item["batch"]) == batch
        }
        actual = set(payload.get("items") or {})
        if actual != expected:
            raise ValueError(
                f"Batch {batch} codes mismatch: missing={sorted(expected - actual)} "
                f"extra={sorted(actual - expected)}"
            )
        overlap = set(predictions) & actual
        if overlap:
            raise ValueError(f"Duplicate prediction codes: {sorted(overlap)}")
        predictions.update(payload["items"])
        completed_batches.append(batch)

    now = datetime.now(timezone.utc).isoformat()
    items = {}
    for code, raw in predictions.items():
        _validate(raw, code)
        meta = manifest_by_code[code]
        image_path = Path(meta["absolute_path"])
        image_sha256 = hashlib.sha256(image_path.read_bytes()).hexdigest()
        parsed = parse_attributes({**raw, "type": raw["raw_vision_type"]})
        attributes = attributes_to_dict(parsed)
        attributes["request_provenance"] = {
            "provider": "codex-desktop",
            "model": MODEL,
            "policy": "calibrated-objective-strong-subjective-weak",
            "batch": int(meta["batch"]),
            "code": code,
        }
        item_id = str(meta["item_id"])
        items[item_id] = {
            "status": "completed",
            "item_type": meta["item_type"],
            "source_color": meta["source_color"],
            "relative_image_path": meta["relative_image_path"],
            "image_sha256": image_sha256,
            "model": MODEL,
            "prompt_version": PROMPT_VERSION,
            "target_sha256": target_hash(
                meta["item_type"], meta["source_name"], meta["source_description"]
            ),
            "attributes": attributes,
            "confidence": float(attributes["confidence"]),
            "attempt_count": 1,
            "latency_ms": 0.0,
            "error_code": "",
            "error_message": "",
            "analyzed_at": now,
            "updated_at": now,
        }
    supplement = {
        "schema_version": SCHEMA_VERSION,
        "updated_at": now,
        "model": MODEL,
        "prompt_version": PROMPT_VERSION,
        "items": items,
        "summary": {
            "target": int(manifest["missing_items"]),
            "completed": len(items),
            "remaining": int(manifest["missing_items"]) - len(items),
            "completed_batches": completed_batches,
        },
    }
    write_json_atomic(SUPPLEMENT_CACHE, supplement)

    legacy = json.loads(LEGACY_CACHE.read_text(encoding="utf-8"))
    hybrid_items = dict(legacy["items"])
    duplicate_ids = set(hybrid_items) & set(items)
    if duplicate_ids:
        raise ValueError(f"Codex supplement overlaps Gemini cache: {len(duplicate_ids)} items")
    hybrid_items.update(items)
    hybrid = {
        "schema_version": SCHEMA_VERSION,
        "updated_at": now,
        "model": "mixed:gemini-2.5-flash+gpt-6.1-sol",
        "prompt_version": "mixed:legacy-gemini+codex-calibrated-objective-v1",
        "items": hybrid_items,
        "summary": {
            "target": int(manifest["all_items"]),
            "gemini_completed": len(legacy["items"]),
            "codex_completed": len(items),
            "available_results": len(hybrid_items),
            "remaining": int(manifest["all_items"]) - len(hybrid_items),
            "completed_batches": completed_batches,
        },
    }
    write_json_atomic(HYBRID_CACHE, hybrid)
    print(json.dumps(hybrid["summary"], ensure_ascii=False))
    print(f"supplement_cache={SUPPLEMENT_CACHE}")
    print(f"hybrid_cache={HYBRID_CACHE}")


if __name__ == "__main__":
    main()
