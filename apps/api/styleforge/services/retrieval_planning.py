"""Structured, request-scoped wardrobe retrieval planning.

The semantic router already owns intent interpretation.  This module only
projects its structured output into bounded slot searches; it never parses the
user request or invents additional constraints.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from styleforge.core.categories import OUTFIT_SLOTS
from styleforge.orchestration.semantic_constraints import (
    observable_material_retrieval_terms,
    product_verification_terms,
    visible_assessment_retrieval_terms,
)


_SLOT_QUERY = {
    "top": "top shirt blouse knitwear",
    "bottom": "trousers pants jeans skirt",
    "one_piece": "dress jumpsuit outfit set",
    "footwear": "shoes footwear boots loafers sneakers",
    "outerwear": "coat jacket blazer outerwear",
    "bag": "bag handbag tote",
    "accessory": "fashion accessory jewellery belt scarf hat",
}


@dataclass(frozen=True, slots=True)
class SlotRetrievalRequest:
    """One explicitly scoped vector search."""

    brief_id: str
    slot: str
    query: str
    limit: int


@dataclass(frozen=True, slots=True)
class StructuredRetrievalPlan:
    """Bounded searches and the user-owned slots they must cover."""

    searches: tuple[SlotRetrievalRequest, ...]
    required_slots: tuple[str, ...]
    candidate_limit: int


def _value(source: Any, key: str, default: Any = "") -> Any:
    if isinstance(source, dict):
        return source.get(key, default)
    return getattr(source, key, default)


def _canonical_slots(values: Iterable[Any]) -> list[str]:
    return list(
        dict.fromkeys(
            str(value)
            for value in values
            if str(value) in OUTFIT_SLOTS
        )
    )


def _choice_slots(slot_choices: Sequence[Any] | None) -> list[str]:
    values: list[Any] = []
    for choice in slot_choices or ():
        values.extend(_value(choice, "slots", ()) or ())
    return _canonical_slots(values)


def _verification_terms_by_slot(
    fit_goals: Sequence[Any] | None,
) -> dict[str, tuple[str, ...]]:
    """Project router-owned product evidence terms into slot searches."""

    grouped: dict[str, list[str]] = {}
    for goal in fit_goals or ():
        if str(_value(goal, "evidence_basis", "")) != "product_verification":
            continue
        slot = str(_value(goal, "slot", ""))
        if slot not in OUTFIT_SLOTS:
            continue
        for value in product_verification_terms(goal):
            term = " ".join(str(value).strip().split())
            if term and term.casefold() not in {
                existing.casefold() for existing in grouped.get(slot, [])
            }:
                grouped.setdefault(slot, []).append(term[:48])
    return {slot: tuple(values[:8]) for slot, values in grouped.items()}


def _visible_material_terms_by_slot(
    fit_goals: Sequence[Any] | None,
) -> dict[str, tuple[str, ...]]:
    """Project bounded visible goals without reparsing the user request."""

    grouped: dict[str, list[str]] = {}
    for goal in fit_goals or ():
        slot = str(_value(goal, "slot", ""))
        if slot != "outfit" and slot not in OUTFIT_SLOTS:
            continue
        terms = [
            *observable_material_retrieval_terms(goal),
            *visible_assessment_retrieval_terms(goal),
        ]
        for term in terms:
            if term.casefold() not in {
                existing.casefold() for existing in grouped.get(slot, [])
            }:
                grouped.setdefault(slot, []).append(term)
    return {slot: tuple(values) for slot, values in grouped.items()}


def _directions(
    base_query: str,
    look_briefs: Sequence[Any] | None,
) -> list[tuple[str, str]]:
    base = " ".join(base_query.strip().split())
    directions: list[tuple[str, str]] = []
    for index, brief in enumerate(look_briefs or (), 1):
        query = str(_value(brief, "retrieval_query", "") or "").strip()
        if not query:
            continue
        brief_id = str(_value(brief, "brief_id", "") or f"look-{index}").strip()
        # The request-level query carries the user's scenario and functional
        # goal. A creative direction refines it; it must never replace it.
        combined = query if base and base.casefold() in query.casefold() else f"{base} {query}"
        directions.append((brief_id, " ".join(combined.split()).strip()))
    if directions:
        return directions[:3]
    return [("request", base)]


def build_structured_retrieval_plan(
    *,
    base_query: str,
    available_slots: Iterable[str],
    required_slots: Sequence[str] | None = None,
    slot_choices: Sequence[Any] | None = None,
    look_briefs: Sequence[Any] | None = None,
    fit_goals: Sequence[Any] | None = None,
    anchor_context: str = "",
    candidate_limit: int = 24,
    per_search_limit: int = 2,
) -> StructuredRetrievalPlan:
    """Project router-owned semantics into batched slot retrievals.

    Required slots are searched first.  Remaining available canonical slots
    preserve enough inventory coverage to form a complete outfit.  Each style
    direction gets an independent search so one dominant query cannot collapse
    all three requested looks into the same neighbourhood.
    """

    available = set(_canonical_slots(available_slots))
    required = _canonical_slots([*(required_slots or ()), *_choice_slots(slot_choices)])
    slots = [slot for slot in required if slot in available]
    slots.extend(slot for slot in OUTFIT_SLOTS if slot in available and slot not in slots)
    directions = _directions(base_query, look_briefs)
    verification_terms = _verification_terms_by_slot(fit_goals)
    visible_material_terms = _visible_material_terms_by_slot(fit_goals)
    anchor = " ".join(anchor_context.strip().split())[:320]
    searches: list[SlotRetrievalRequest] = []
    # Product evidence is a separate retrieval objective. Mixing walking,
    # cushioning or insulation terms only into an occasion/style query lets
    # visual similarity dominate and can hide the few catalog items that
    # actually carry the required evidence.
    for slot in slots:
        if not verification_terms.get(slot):
            continue
        searches.append(
            SlotRetrievalRequest(
                brief_id=f"evidence-{slot}",
                slot=slot,
                query=(
                    f"{_SLOT_QUERY[slot]} {' '.join(verification_terms[slot])}"
                )[:500],
                limit=max(1, int(per_search_limit)),
            )
        )
    for brief_id, direction_query in directions:
        for slot in slots:
            parts = [direction_query, _SLOT_QUERY[slot]]
            if verification_terms.get(slot):
                parts.append(" ".join(verification_terms[slot]))
            material_terms = [
                *visible_material_terms.get("outfit", ()),
                *visible_material_terms.get(slot, ()),
            ]
            if material_terms:
                parts.append(" ".join(dict.fromkeys(material_terms)))
            if anchor:
                parts.append(f"compatible with {anchor}")
            searches.append(
                SlotRetrievalRequest(
                    brief_id=brief_id,
                    slot=slot,
                    query=" ".join(part for part in parts if part).strip()[:500],
                    limit=max(1, int(per_search_limit)),
                )
            )
    return StructuredRetrievalPlan(
        searches=tuple(searches),
        required_slots=tuple(slot for slot in required if slot in available),
        candidate_limit=max(1, int(candidate_limit)),
    )


__all__ = [
    "SlotRetrievalRequest",
    "StructuredRetrievalPlan",
    "build_structured_retrieval_plan",
]
