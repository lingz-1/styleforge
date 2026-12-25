"""Repair legacy duplicate deliveries without collapsing independent events."""

from __future__ import annotations

from typing import Any

from styleforge.repositories import preference_evidence_repository
from styleforge.repositories.preference_scope import lock_user, scope_key
from styleforge.services.memory_aggregator import recompute_preference


def consolidate_session(
    connection: Any,
    user_id: str,
    session_id: str = "",
    *,
    limit: int = 1000,
) -> dict[str, Any]:
    """Only identical claims from the same identifiable event can be merged.

    Origin IDs identify deliveries across sessions. Anonymous observations are
    independent, even when their contents are identical.
    """
    lock_user(connection, user_id)
    rows = preference_evidence_repository.list_evidence(connection, user_id, limit=limit)
    best: dict[tuple[Any, ...], dict[str, Any]] = {}
    affected: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    removed = 0
    for row in rows:
        if not row["origin_id"] and row["event_id"] is None:
            continue
        key = (row["dimension"], row["attribute"], row["value"], scope_key(row["scope"]))
        identity = row["origin_id"] or row["event_id"]
        delivery = (*key, row["polarity"], row["source"], identity)
        previous = best.get(delivery)
        if previous is None:
            best[delivery] = row
            continue
        # Preserve the strongest observation, preferring the original on ties.
        if row["strength"] >= previous["strength"]:
            best[delivery], duplicate = row, previous
        else:
            duplicate = row
        preference_evidence_repository.delete_evidence(connection, duplicate["evidence_id"])
        affected[key] = row["scope"]
        removed += 1

    for (dimension, attribute, value, _), scope in affected.items():
        recompute_preference(connection, user_id, dimension, attribute, value, scope=scope)
    return {"deduped": removed, "recomputed": len(affected)}


__all__ = ["consolidate_session"]
