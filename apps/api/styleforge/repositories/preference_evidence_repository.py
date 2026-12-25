"""Standardized preference evidence (the interpretation layer).

An evidence is a normalized claim extracted from either a user request (LLM) or
a raw behavior event (deterministic rules): ``attribute`` + ``value`` +
``polarity`` + ``strength`` + ``scope``. The aggregated preference model in
``preference_model`` is derived from these rows, never stored directly here.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from styleforge.repositories.database import Connection, Row
from styleforge.repositories.preference_scope import lock_user, normalize_scope, scope_key

POLARITIES = ("positive", "negative")

# The boundary remains in force after a preference has been revived.
_VISIBLE = """
    NOT EXISTS (
        SELECT 1 FROM preference_model p
        WHERE p.user_id = e.user_id AND p.dimension = e.dimension
          AND p.attribute = e.attribute AND p.value = e.value
          AND p.scope_json = e.scope_json AND p.forgotten_at >= e.created_at
    )
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_polarity(polarity: str) -> str:
    if polarity not in POLARITIES:
        raise ValueError(f"invalid polarity: {polarity}")
    return polarity


def _row_to_evidence(row: Row) -> dict[str, Any]:
    return {
        "evidence_id": row["evidence_id"],
        "user_id": row["user_id"],
        "dimension": row["dimension"],
        "attribute": row["attribute"],
        "value": row["value"],
        "polarity": row["polarity"],
        "strength": row["strength"],
        "scope": normalize_scope(json.loads(row["scope_json"] or "{}")),
        "source": row["source"],
        "event_id": row["event_id"],
        "origin_id": row["origin_id"],
        "created_at": row["created_at"],
    }


def add_evidence(
    connection: Connection,
    user_id: str,
    attribute: str,
    value: str,
    *,
    dimension: str = "",
    polarity: str = "positive",
    strength: float = 0.5,
    scope: dict[str, Any] | None = None,
    source: str = "llm_request",
    event_id: int | None = None,
    origin_id: str = "",
    lifecycle_override: str = "",
    observed_at: str | None = None,
) -> dict[str, Any]:
    """Return the inserted evidence, or an empty dict for a stale or replayed event."""
    if not user_id.strip():
        raise ValueError("user_id cannot be empty")
    attribute = str(attribute).strip().lower()
    value = str(value).strip().lower()
    if not attribute or not value:
        raise ValueError("attribute and value cannot be empty")
    _validate_polarity(polarity)
    if not 0.0 <= float(strength) <= 1.0:
        raise ValueError("strength must be between 0 and 1")
    timestamp = _now()
    if observed_at:
        observed = datetime.fromisoformat(observed_at)
        if observed.tzinfo is None:
            observed = observed.replace(tzinfo=timezone.utc)
        timestamp = observed.astimezone(timezone.utc).isoformat()
    lock_user(connection, user_id)
    key = (user_id, dimension, attribute, value, scope_key(scope))
    if connection.execute(
        """
        SELECT 1 FROM preference_model
        WHERE user_id = %s AND dimension = %s AND attribute = %s AND value = %s
          AND scope_json = %s AND forgotten_at >= %s
        """,
        (*key, timestamp),
    ).fetchone():
        return {}
    if origin_id or event_id is not None:
        duplicate = connection.execute(
            """
            SELECT 1 FROM preference_evidence
            WHERE user_id = %s AND dimension = %s AND attribute = %s AND value = %s
              AND scope_json = %s AND polarity = %s AND source = %s
              AND origin_id = %s AND (origin_id <> '' OR event_id = %s)
            LIMIT 1
            """,
            (*key, polarity, source, origin_id, event_id),
        ).fetchone()
        if duplicate:
            return {}
    cursor = connection.execute(
        """
        INSERT INTO preference_evidence(
            user_id, dimension, attribute, value, polarity, strength,
            scope_json, source, event_id, origin_id, lifecycle_override, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING *
        """,
        (
            user_id,
            dimension,
            attribute,
            value,
            polarity,
            float(strength),
            key[-1],
            source,
            event_id,
            origin_id,
            lifecycle_override,
            timestamp,
        ),
    )
    return _row_to_evidence(cursor.fetchone())


def aggregate_evidence_for_key(
    connection: Connection, user_id: str, dimension: str, attribute: str, value: str,
    *, scope: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Full totals and the latest observation in one consistent snapshot."""
    row = connection.execute(
        f"""
        WITH history AS NOT MATERIALIZED (
            SELECT source, lifecycle_override, scope_json, created_at, evidence_id, polarity, strength::double precision AS strength
            FROM preference_evidence e
            WHERE user_id = %s AND dimension = %s AND attribute = %s AND value = %s
              AND scope_json = %s AND {_VISIBLE}
        ), correction AS (
            SELECT created_at, evidence_id, polarity, lifecycle_override FROM history WHERE starts_with(source, 'explicit')
            ORDER BY created_at DESC, evidence_id DESC LIMIT 1
        ), scored AS (
            SELECT h.*, c.evidence_id IS NULL OR
                   (h.created_at, h.evidence_id) >= (c.created_at, c.evidence_id) AS current_period
            FROM history h LEFT JOIN correction c ON TRUE
        ), recent AS (
            SELECT * FROM scored WHERE current_period
            ORDER BY created_at DESC, evidence_id DESC LIMIT 3
        )
        SELECT latest.source, latest.scope_json, latest.created_at, latest.polarity,
               (SELECT lifecycle_override FROM correction) AS lifecycle_override,
               (SELECT polarity FROM correction) AS explicit_polarity, totals.*,
               (SELECT count(*) FROM recent WHERE polarity = 'positive' AND strength > 0) AS recent_positive,
               (SELECT count(*) FROM recent WHERE polarity = 'negative' AND strength > 0) AS recent_negative
        FROM (SELECT * FROM recent ORDER BY created_at DESC, evidence_id DESC LIMIT 1) latest
        CROSS JOIN (
            SELECT count(*) FILTER (WHERE polarity = 'positive') AS positives,
                   count(*) FILTER (WHERE polarity = 'negative') AS negatives,
                   sum(CASE WHEN polarity = 'positive' THEN strength ELSE 0 END) AS support,
                   sum(CASE WHEN polarity = 'negative' THEN strength ELSE 0 END) AS opposition,
                   count(*) FILTER (WHERE current_period AND polarity = 'positive') AS current_positives,
                   count(*) FILTER (WHERE current_period AND polarity = 'negative') AS current_negatives,
                   sum(CASE WHEN current_period AND polarity = 'positive' THEN strength ELSE 0 END) AS current_support,
                   sum(CASE WHEN current_period AND polarity = 'negative' THEN strength ELSE 0 END) AS current_opposition
            FROM scored
        ) totals
        """,
        (user_id, dimension, attribute, value, scope_key(scope)),
    ).fetchone()
    return dict(row) if row else None


def list_evidence_for_key(
    connection: Connection,
    user_id: str,
    dimension: str,
    attribute: str,
    value: str,
    *,
    limit: int = 1000,
    scope: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Bounded inspection of evidence rows, oldest-first."""
    rows = connection.execute(
        f"""
        SELECT e.* FROM preference_evidence e
        WHERE user_id = %s AND dimension = %s AND attribute = %s AND value = %s
          AND (%s OR scope_json = %s) AND {_VISIBLE}
        ORDER BY created_at ASC, evidence_id ASC
        LIMIT %s
        """,
        (user_id, dimension, attribute, value, scope is None, scope_key(scope), limit),
    ).fetchall()
    return [_row_to_evidence(row) for row in rows]


def list_evidence(
    connection: Connection,
    user_id: str,
    *,
    attribute: str | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """Newest-first evidence rows for a user, optionally filtered by attribute."""
    rows = connection.execute(
        f"""
        SELECT e.* FROM preference_evidence e
        WHERE user_id = %s AND (%s OR attribute = %s) AND {_VISIBLE}
        ORDER BY created_at DESC, evidence_id DESC
        LIMIT %s
        """,
        (user_id, attribute is None, attribute, limit),
    ).fetchall()
    return [_row_to_evidence(row) for row in rows]


def delete_evidence(connection: Connection, evidence_id: int) -> bool:
    """Hard-delete one evidence row (used by consolidation to de-duplicate)."""
    cursor = connection.execute(
        "DELETE FROM preference_evidence WHERE evidence_id = %s",
        (evidence_id,),
    )
    return cursor.rowcount > 0


__all__ = [
    "POLARITIES",
    "add_evidence",
    "list_evidence",
    "list_evidence_for_key",
    "aggregate_evidence_for_key",
    "delete_evidence",
]
