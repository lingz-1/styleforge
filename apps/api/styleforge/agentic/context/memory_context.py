"""PreferenceRetriever (H3a-4): layered Top-K recall of long-term preferences.

Read-chain priority (frozen 原则 b): Current Turn (D layer) → Thread
(``thread_context``) → Short-term → Contextual → Stable → Avoidances. This
retriever serves ONLY the long-term tail; the Thread layer lives in
``thread_context`` and the two chains NEVER promote into each other.

It reuses the legacy ``memory_resolver.resolve`` as its gate (decay / expiry /
contextual matching / confidence bars / per-agent bucket mask), then re-ranks
each returned pack into a flat, layer-labelled list capped per layer and
rendered in read-chain order (total ``top_k`` = 8).

Iron rule (frozen): this module is read-chain only — it imports no
``apply_evidence`` / ``preference_model_repository`` symbols and never writes to
the user profile. A turn-scoped preference ("这次想穿黑一点") lives in
ThreadPreferenceView and never reaches ``raw_preferences``.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

from styleforge.services.memory_resolver import AGENT_BUCKETS, resolve as resolve_pack

# Layer render order = read-chain priority. Role caps keep preference context
# subordinate to the current turn and the immutable TaskSpec.
_LAYER_ORDER = (
    "short_term_preferences",
    "contextual_preferences",
    "stable_preferences",
    "avoidances",
)
_LAYER_CAPS = {
    "short_term_preferences": 3,
    "contextual_preferences": 3,
    "stable_preferences": 4,
    "avoidances": 3,
}
_LAYER_LABELS = {
    "short_term_preferences": "短期偏好",
    "contextual_preferences": "场景偏好",
    "stable_preferences": "长期偏好",
    "avoidances": "避免",
}
_TOP_K = 8
_AGENT_TOP_K = {
    "research": 3,
    "stylist": 4,
    "stylist_batch": 4,
    "critic": 3,
    "critic_batch": 3,
    "extension": 4,
    "research_synthesizer": 0,
}
_SCOPE_WEIGHT = 1.1  # a contextual preference is current-scene relevant
_RECENCY_DECAY = 0.01  # exp(-0.01 * days)
_MIN_SCORE = 0.18


def _parse_ts(value: str) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _entry_terms(entry: dict[str, Any]) -> list[str]:
    """Semantic terms used for relevance: dimension/value + scope tags."""
    terms: list[str] = []
    for key in ("dimension", "category", "attribute", "value", "content"):
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            terms.append(value.strip().lower())
    scope = entry.get("scope") or {}
    for key in ("occasions", "seasons", "formality", "style", "category"):
        value = scope.get(key)
        if isinstance(value, str) and value.strip():
            terms.append(value.strip().lower())
        elif isinstance(value, list):
            terms.extend(str(item).lower() for item in value if item)
    conditions = scope.get("conditions") or {}
    if isinstance(conditions, dict):
        terms.extend(str(value).lower() for value in conditions.values() if value)
    return terms


def _preference_key(entry: dict[str, Any]) -> tuple[Any, ...]:
    """Return a stable key so one preference cannot occupy multiple layers."""

    preference_id = entry.get("preference_id") or entry.get("evidence_id")
    if preference_id not in (None, ""):
        return ("id", str(preference_id))
    scope = entry.get("scope") or {}
    return (
        "semantic",
        str(entry.get("dimension") or ""),
        str(entry.get("attribute") or ""),
        str(entry.get("value") or entry.get("content") or ""),
        str(entry.get("polarity") or ""),
        str(scope.get("type") or ""),
        tuple(sorted(str(item) for item in scope.get("occasions") or ())),
        str(scope.get("formality") or ""),
        tuple(sorted(str(item) for item in scope.get("seasons") or ())),
        tuple(sorted((scope.get("conditions") or {}).items())),
    )


def _thread_overridden_attributes(state: dict[str, Any]) -> set[str]:
    """Attributes explicitly set in this thread override profile memories."""

    view = ((state.get("thread_context") or {}).get("thread_preferences") or {})
    attributes: set[str] = set()
    for bucket in ("preferences", "constraints", "style_adjustments"):
        for item in view.get(bucket) or ():
            attribute = str(item.get("attribute") or "").strip()
            if attribute:
                attributes.add(attribute)
    return attributes


class PreferenceRetriever:
    """No-DB layered recall over the raw preference list (read-chain tail)."""

    def __init__(self, *, top_k: int = _TOP_K, now: Any = None) -> None:
        self.top_k = top_k
        self._now = now

    def retrieve(self, agent: str, state: dict[str, Any]) -> list[dict[str, Any]]:
        """Rank + flatten ``state["raw_preferences"]`` by read-chain layer."""
        if agent not in AGENT_BUCKETS:
            return []
        raw = list(state.get("raw_preferences") or [])
        overridden = _thread_overridden_attributes(state)
        if overridden:
            raw = [
                item for item in raw
                if str(item.get("attribute") or item.get("dimension") or "") not in overridden
                and not overridden.intersection((item.get("scope") or {}).get("conditions") or {})
            ]
        if not raw:
            return []
        request_text = str(state.get("request") or "")
        signature = {"practical_context": request_text}
        for key in ("season", "occasion", "formality"):
            if state.get(key):
                signature[key] = state[key]
        pack = resolve_pack(
            raw,
            request_signature=signature,
            agent_role=agent,
            session_signals=(state.get("thread_context") or {}).get("session_signals"),
            now=self._now,
            # Rank the complete eligible pool before enforcing any Top-K cap.
            bucket_limit=None,
        )
        flat: list[dict[str, Any]] = []
        seen: set[tuple[Any, ...]] = set()
        role_limit = min(self.top_k, _AGENT_TOP_K.get(agent, self.top_k))
        if role_limit <= 0:
            return []
        for layer in _LAYER_ORDER:
            entries = list(pack.get(layer) or [])
            ranked = sorted(
                ((self._score(item, request_text), item) for item in entries),
                key=lambda pair: pair[0],
                reverse=True,
            )
            count = 0
            for score, entry in ranked:
                if score < _MIN_SCORE:
                    break
                key = _preference_key(entry)
                if key in seen:
                    continue
                seen.add(key)
                flat.append({**entry, "layer": layer, "layer_label": _LAYER_LABELS[layer]})
                if len(flat) >= role_limit:
                    return flat
                count += 1
                if count >= _LAYER_CAPS[layer]:
                    break
        return flat

    # -- scoring ------------------------------------------------------------

    def _score(self, entry: dict[str, Any], request_text: str) -> float:
        confidence = float(entry.get("confidence") or 0.0)
        relevance = self._relevance(entry, request_text)
        scope = (entry.get("scope") or {}).get("type")
        scope_weight = _SCOPE_WEIGHT if scope == "contextual" else 1.0
        return confidence * relevance * scope_weight * self._recency(entry)

    def _relevance(self, entry: dict[str, Any], request_text: str) -> float:
        """Prefer direct matches without treating every old memory as relevant."""

        if not request_text.strip():
            return 1.0
        terms = _entry_terms(entry)
        if not terms:
            return 0.15
        if any(term and term in request_text.lower() for term in terms):
            return 1.0
        scope = entry.get("scope") or {}
        if scope.get("type") == "contextual":
            # The resolver already proved that this context matches.
            return 0.8
        source = str(entry.get("source") or "")
        if source in {"explicit_preference", "explicit_statement", "manual"}:
            return 0.6
        if (entry.get("lifecycle") or "") == "long_term":
            return 0.35
        return 0.15

    def _recency(self, entry: dict[str, Any]) -> float:
        observed = (
            entry.get("last_observed_at")
            or entry.get("updated_at")
            or entry.get("created_at")
            or ""
        )
        parsed = _parse_ts(observed)
        if parsed is None:
            return 1.0
        now = self._now or datetime.now(timezone.utc)
        try:
            days = max(0.0, (now - parsed).total_seconds() / 86400.0)
        except TypeError:
            return 1.0
        return math.exp(-_RECENCY_DECAY * days)


__all__ = ["PreferenceRetriever"]
