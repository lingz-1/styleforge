"""Aggregate standardized evidence into the dimensioned preference model.

Per the scheme, aggregation is fully deterministic (LLM only interprets, this
code manages memory). Each preference row is *recomputed from its complete
evidence history* on every call — never from a running counter — so the update
is idempotent and consolidation can re-run it safely after de-duplicating
evidence.

Confidence follows the scheme's support/contradiction formula:
    confidence = clamp(0.2 + 0.55 * dominant/(dominant+other+0.5)
                       + 0.25 * min(dominant_count, 5)/5, 0, 1)
where ``dominant`` is the score of the net polarity side.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any

from styleforge.repositories import preference_evidence_repository, preference_model_repository
from styleforge.repositories.preference_scope import lock_user, normalize_scope, scope_key

_SHORT_TERM_DAYS = 30
_CANDIDATE_DAYS = 90

_LONG_TERM_THRESHOLD = 6
_CANDIDATE_THRESHOLD = 3


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _net_polarity(support_score: float, contradiction_score: float) -> str:
    return "positive" if support_score >= contradiction_score else "negative"


def _lifecycle_for(
    dominant_count: int,
    last_source: str,
    recent_opposition: int,
) -> str:
    """Upgrade on repeated support; explicit statements go straight to long-term."""
    if last_source.startswith("explicit"):
        return "long_term"
    # Derive the downgrade from evidence, never from the previous output:
    # rebuilding an unchanged history must not repeatedly demote a preference.
    if recent_opposition >= 3:
        return "long_term_candidate" if dominant_count >= _LONG_TERM_THRESHOLD else "short_term"
    if dominant_count >= _LONG_TERM_THRESHOLD:
        return "long_term"
    if dominant_count >= _CANDIDATE_THRESHOLD:
        return "long_term_candidate"
    return "short_term"


def _decay_policy_for(lifecycle: str, last_source: str) -> str:
    if lifecycle == "long_term":
        return "none" if last_source.startswith("explicit") else "slow"
    return "normal"


def _expires_at_for(lifecycle: str, observed_at: str) -> str:
    if lifecycle == "long_term":
        return ""
    days = _SHORT_TERM_DAYS if lifecycle == "short_term" else _CANDIDATE_DAYS
    return (datetime.fromisoformat(observed_at) + timedelta(days=days)).isoformat()


def _confidence_for(
    polarity: str,
    support_score: float,
    contradiction_score: float,
    dominant_count: int,
) -> float:
    if polarity == "negative":
        dominant = contradiction_score
        other = support_score
    else:
        dominant = support_score
        other = contradiction_score
    ratio = dominant / (dominant + other + 0.5)
    return _clamp(0.2 + 0.55 * ratio + 0.25 * min(dominant_count, 5) / 5)


def recompute_preference(
    connection: Any,
    user_id: str,
    dimension: str,
    attribute: str,
    value: str,
    *,
    scope: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Rebuild one preference row from its full evidence history."""
    lock_user(connection, user_id)
    scope = normalize_scope(scope)
    stats = preference_evidence_repository.aggregate_evidence_for_key(
        connection, user_id, dimension, attribute, value, scope=scope
    )
    if not stats:
        # No evidence left (e.g. consolidation removed duplicates): drop the row.
        existing = preference_model_repository.get_preference_by_key(
            connection, user_id, dimension, attribute, value, scope=scope
        )
        if existing is not None and existing["active"]:
            preference_model_repository.soft_forget(connection, user_id, existing["preference_id"])
        return {}
    # An explicit correction starts a new scoring period. Retain lifetime
    # totals for auditing, but don't resurrect old votes on the next event.
    support_score = float(stats["current_support"])
    contradiction_score = float(stats["current_opposition"])
    support_count = stats["current_positives"]
    contradiction_count = stats["current_negatives"]
    last_source = stats["source"]
    polarity = _net_polarity(support_score, contradiction_score)
    if last_source.startswith("explicit"):
        polarity = stats["polarity"]
    dominant_count = support_count if polarity == "positive" else contradiction_count
    recent_opposition = stats["recent_negative" if polarity == "positive" else "recent_positive"]
    # A weak follow-up does not by itself revoke a direct statement.
    still_explicit = stats["explicit_polarity"] == polarity and recent_opposition < 3
    policy_source = "explicit" if still_explicit else last_source
    lifecycle = _lifecycle_for(dominant_count, policy_source, recent_opposition)
    if still_explicit and stats["lifecycle_override"]:
        lifecycle = stats["lifecycle_override"]
    confidence = _confidence_for(
        polarity, support_score, contradiction_score, dominant_count
    )
    source_summary = {
        "last_source": last_source, "samples": stats["positives"] + stats["negatives"],
        "current_samples": support_count + contradiction_count,
    }
    return preference_model_repository.upsert_preference(
        connection,
        user_id,
        dimension=dimension,
        attribute=attribute,
        value=value,
        polarity=polarity,
        lifecycle=lifecycle,
        scope=scope,
        confidence=confidence,
        support_score=round(stats["support"], 4),
        contradiction_score=round(stats["opposition"], 4),
        support_count=stats["positives"],
        contradiction_count=stats["negatives"],
        source_summary=source_summary,
        decay_policy=_decay_policy_for(lifecycle, policy_source),
        last_observed_at=stats["created_at"],
        expires_at=_expires_at_for(lifecycle, stats["created_at"]),
    )


_CONFLICT_PENALTY = 0.9


def _apply_conflict_penalty(
    connection: Any,
    user_id: str,
    preference: dict[str, Any],
) -> dict[str, Any] | None:
    """Soften a *global* preference that directly contradicts another value of
    the same attribute (e.g. ``style=极简 positive`` vs ``style=复古 negative``).

    Per the scheme, only "same attribute + same context + opposite preference"
    is a real conflict. Contextual preferences are already isolated by their
    scene, so this pass only looks at global rows. The tension is recorded in
    ``source_summary.conflict_with`` instead of deleting either row, and both
    sides lose a bit of confidence so neither reads as a strong global claim.
    Returns the updated row (or ``None`` when untouched) so the caller can
    detect changes.
    """
    if (preference.get("scope") or {}).get("type") != "global":
        return None
    rows = connection.execute(
        """
        SELECT value FROM preference_model
        WHERE user_id = %s AND dimension = %s AND attribute = %s
          AND value <> %s AND active = 1
          AND polarity <> %s AND scope_json = %s
        ORDER BY value
        """,
        (user_id, preference["dimension"], preference["attribute"], preference["value"],
         preference["polarity"], scope_key(None)),
    ).fetchall()
    # Only a same-context (global) opposite is a real conflict; contextual rows
    # are isolated by their scene and must neither trigger nor receive a marker.
    conflicting = [row["value"] for row in rows]
    source_summary = dict(preference.get("source_summary") or {})
    if conflicting == source_summary.get("conflict_with", []):
        return None
    base = source_summary.pop("unpenalized_confidence", preference["confidence"])
    source_summary.pop("conflict_with", None)
    if conflicting:
        source_summary["conflict_with"] = conflicting
        source_summary["unpenalized_confidence"] = base
    return preference_model_repository.upsert_preference(
        connection,
        user_id,
        dimension=preference["dimension"],
        attribute=preference["attribute"],
        value=preference["value"],
        polarity=preference["polarity"],
        lifecycle=preference["lifecycle"],
        scope=preference.get("scope"),
        confidence=round(base * _CONFLICT_PENALTY, 4) if conflicting else base,
        support_score=preference["support_score"],
        contradiction_score=preference["contradiction_score"],
        support_count=preference["support_count"],
        contradiction_count=preference["contradiction_count"],
        source_summary=source_summary,
        decay_policy=preference["decay_policy"],
        last_observed_at=preference["last_observed_at"],
        expires_at=preference["expires_at"],
    )


def apply_evidence(
    connection: Any,
    user_id: str,
    evidence_list: list[dict[str, Any]],
    *,
    observed_at: str | None = None,
    origin_id: str = "",
) -> list[dict[str, Any]]:
    """Persist evidence rows, then recompute the affected preference rows.

    Returns the updated preference dicts (one per distinct key touched).
    """
    if not evidence_list:
        return []
    lock_user(connection, user_id)
    keys: dict[tuple[str, str, str, str], None] = {}
    for evidence in evidence_list:
        attribute = str(evidence.get("attribute") or "").strip().lower()
        value = str(evidence.get("value") or "").strip().lower()
        dimension = str(evidence.get("dimension") or "").strip().lower()
        if not attribute or not value:
            continue
        persisted = preference_evidence_repository.add_evidence(
            connection,
            user_id,
            attribute,
            value,
            dimension=dimension,
            polarity=evidence.get("polarity", "positive"),
            strength=float(evidence["strength"] if evidence.get("strength") is not None else 0.5),
            scope=evidence.get("scope") or {"type": "global"},
            source=evidence.get("source") or "llm_request",
            event_id=evidence.get("event_id"),
            origin_id=origin_id or evidence.get("origin_id") or "",
            observed_at=observed_at or evidence.get("observed_at"),
            lifecycle_override=(
                evidence.get("lifecycle_override") or ""
                if evidence.get("source") == "explicit_correction" else ""
            ),
        )
        if persisted:
            keys[(dimension, attribute, value, scope_key(persisted["scope"]))] = None
    updated: list[dict[str, Any]] = []
    attributes_affected: set[tuple[str, str]] = set()
    for dimension, attribute, value, key in keys:
        preference = recompute_preference(
            connection, user_id, dimension, attribute, value, scope=json.loads(key)
        )
        if preference:
            updated.append(preference)
        if key == scope_key(None):
            attributes_affected.add((dimension, attribute))
    # Cross-value conflict pass: re-evaluate every active row of each affected
    # attribute so both sides of a global contradiction get the penalty and the
    # ``conflict_with`` marker, not just whichever row was written last.
    if attributes_affected:
        all_rows = preference_model_repository.list_preferences(
            connection, user_id, limit=None
        )
        for row in all_rows:
            if (row["dimension"], row["attribute"]) in attributes_affected:
                _apply_conflict_penalty(connection, user_id, row)
    return updated


__all__ = ["apply_evidence", "recompute_preference"]
