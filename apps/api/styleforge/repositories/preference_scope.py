"""One canonical key for preference storage, scoring and event deduplication."""

from __future__ import annotations

import json
from typing import Any

from styleforge.repositories.database import Connection


def normalize_scope(scope: dict[str, Any] | None) -> dict[str, Any]:
    raw = scope if isinstance(scope, dict) else {}
    fields: dict[str, Any] = {}
    for name in ("occasions", "seasons"):
        items = raw.get(name) or []
        if isinstance(items, str):
            items = [items]
        if isinstance(items, (list, tuple, set)):
            values = {item.strip().lower() for item in items if isinstance(item, str) and item.strip()}
            if values:
                fields[name] = sorted(values)
    formality = str(raw.get("formality") or "").strip().lower()
    if formality:
        fields["formality"] = formality
    conditions = raw.get("conditions")
    if isinstance(conditions, dict):
        clean = {
            str(key).strip().lower(): value.strip().lower()
            for key, value in conditions.items()
            if str(key).strip() and isinstance(value, str) and value.strip()
        }
        if clean:
            fields["conditions"] = dict(sorted(clean.items()))
    contextual = fields or str(raw.get("type") or "").strip().lower() == "contextual"
    return {"type": "contextual" if contextual else "global", **fields}


def scope_key(scope: dict[str, Any] | None) -> str:
    normalized = normalize_scope(scope)
    # Keep the database default and legacy unscoped evidence in the same bucket.
    if normalized["type"] == "global":
        return "{}"
    return json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def lock_user(connection: Connection, user_id: str) -> None:
    """Serialize read/aggregate/write operations until the caller commits."""
    connection.execute(
        "SELECT pg_advisory_xact_lock(hashtextextended(%s, 24))", (f"preference:{user_id}",)
    )
