"""Versioned visual-attribute cache for the frozen P-Outfit evaluation set."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "styleforge.p-outfit-vision.v1"


def load_visual_attribute_cache(path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported P-Outfit visual attribute cache schema")
    items = payload.get("items")
    if not isinstance(items, dict):
        raise ValueError("P-Outfit visual attribute cache must contain an items object")
    completed: dict[str, dict[str, Any]] = {}
    for dataset_item_id, entry in items.items():
        if not isinstance(entry, dict) or entry.get("status") != "completed":
            continue
        attributes = entry.get("attributes")
        if isinstance(attributes, dict):
            completed[str(dataset_item_id)] = entry
    return completed


def catalog_attributes_from_cache_entry(entry: dict[str, Any]) -> dict[str, Any]:
    attributes = entry.get("attributes")
    if not isinstance(attributes, dict):
        return {}
    confidence = attributes.get("confidence", entry.get("confidence", 0.0))
    return {
        "vision_analysis": {
            "schema_version": SCHEMA_VERSION,
            "model": str(entry.get("model") or ""),
            "prompt_version": str(entry.get("prompt_version") or ""),
            "image_sha256": str(entry.get("image_sha256") or ""),
            "confidence": confidence,
            "analyzed_at": str(entry.get("analyzed_at") or ""),
            "attributes": attributes,
        }
    }
