"""Deterministic requirement-to-item evidence used by runtime critics.

The semantic router owns requirement interpretation.  This module only checks
router-supplied product-verification terms against authoritative catalog text;
it never reparses the user's request and never treats visual hints as proof of
hidden product performance.
"""

from __future__ import annotations

from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from styleforge.core.categories import OutfitSlot, infer_slot
from styleforge.orchestration.semantic_constraints import (
    SemanticFitGoal,
    matches_product_evidence_term,
    normalize_evidence,
    product_evidence_terms_sufficient,
    product_verification_terms,
)
from styleforge.services.item_evidence import feature_sources


class ProductEvidenceCitation(BaseModel):
    """One exact catalog field supporting a router-owned verification term."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    item_id: str
    source: Literal["catalog_name", "catalog_description", "catalog_feature"]
    matched_term: str
    quote: str = Field(min_length=1, max_length=320)


class RequirementEvidenceRow(BaseModel):
    """Frozen objective result for one required product-verification goal."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    requirement_index: int = Field(ge=0)
    requirement_id: str
    source_text: str
    slot: OutfitSlot | Literal["outfit"]
    priority: Literal["required"] = "required"
    evidence_basis: Literal["product_verification"] = "product_verification"
    status: Literal["supported", "unknown"]
    item_ids: tuple[str, ...] = ()
    evidence: tuple[ProductEvidenceCitation, ...] = ()
    validator: Literal["deterministic_catalog_evidence_v2"] = "deterministic_catalog_evidence_v2"

    def evidence_note(self) -> str:
        if self.status == "unknown":
            return f"商品目录未找到可验证证据：{self.source_text}"[:60]
        first = self.evidence[0]
        return f"{first.item_id} 的 {first.source} 明确包含 {first.matched_term}"[:60]


class CandidateEvidenceMatrix(BaseModel):
    """Objective evidence rows for one candidate outfit."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    candidate_index: int = Field(ge=1)
    rows: tuple[RequirementEvidenceRow, ...] = ()


class ProductEvidenceCandidateGroup(BaseModel):
    """Catalog-grounded candidates for one router-owned product goal."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    requirement_id: str
    source_text: str
    slot: OutfitSlot | Literal["outfit"]
    status: Literal["supported", "unknown"]
    item_ids: tuple[str, ...] = ()
    evidence: tuple[ProductEvidenceCitation, ...] = ()


class ProductEvidenceCandidateSelection(BaseModel):
    """Bounded evidence lane used before semantic candidate truncation."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    groups: tuple[ProductEvidenceCandidateGroup, ...] = ()
    item_ids: tuple[str, ...] = ()
    unresolved_requirement_ids: tuple[str, ...] = ()


class ProductEvidenceRuntimeContext(BaseModel):
    """Typed requirement-to-item evidence passed between workflow agents."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    groups: tuple[ProductEvidenceCandidateGroup, ...] = ()
    pinned_item_ids: tuple[str, ...] = ()
    visible_item_ids: tuple[str, ...] = ()
    unresolved_requirement_ids: tuple[str, ...] = ()
    validator: Literal["deterministic_catalog_evidence_v2"] = "deterministic_catalog_evidence_v2"


def _requirement_index(requirements: Sequence[str], source_text: str) -> int | None:
    target = normalize_evidence(source_text)
    for index, requirement in enumerate(requirements):
        if normalize_evidence(requirement) == target:
            return index
    return None


def _catalog_fields(item: Any) -> tuple[tuple[str, str], ...]:
    sources = feature_sources(item)
    values: list[tuple[str, str]] = []
    name = str(getattr(item, "name", "") or "").strip()
    description = str(getattr(item, "description", "") or "").strip()
    if name:
        values.append(("catalog_name", name))
    if description:
        values.append(("catalog_description", description))
    values.extend(("catalog_feature", str(value).strip()) for value in sources["catalog"] if str(value).strip())
    return tuple(values)


def _parsed_product_goals(
    fit_goals: Sequence[Any] | None,
    *,
    strict: bool,
) -> list[tuple[int, SemanticFitGoal]]:
    parsed: list[tuple[int, SemanticFitGoal]] = []
    for index, value in enumerate(fit_goals or ()):
        try:
            goal = value if isinstance(value, SemanticFitGoal) else SemanticFitGoal.model_validate(value)
        except (TypeError, ValueError):
            if strict:
                raise
            continue
        if goal.priority == "required" and goal.evidence_basis == "product_verification":
            parsed.append((index, goal))
    return parsed


def _item_goal_citations(
    item: Any, goal: SemanticFitGoal, *, legacy_outfit_scope: bool = False,
) -> tuple[ProductEvidenceCitation, ...]:
    # Unbound legacy goals cannot borrow evidence from an arbitrary garment.
    if not (legacy_outfit_scope and goal.slot == "outfit") and infer_slot(str(getattr(item, "item_type", ""))) != goal.slot:
        return ()
    citations: list[ProductEvidenceCitation] = []
    for source, value in _catalog_fields(item):
        for term in product_verification_terms(goal):
            if matches_product_evidence_term(str(term), value):
                citations.append(ProductEvidenceCitation(
                    item_id=str(getattr(item, "item_id", "")),
                    source=source,
                    matched_term=str(term),
                    quote=value[:320],
                ))
    if not product_evidence_terms_sufficient(
        goal,
        tuple(citation.matched_term for citation in citations),
    ):
        return ()
    # Add the catalog's own intended-use statement alongside a terse feature
    # tag. Context cannot turn a failed evidence check into a passing one.
    if goal.capability == "training" and not any(c.source == "catalog_description" for c in citations):
        description = str(getattr(item, "description", "") or "").strip()[:320]
        for phrase in ("适合训练", "适用于训练", "适合运动", "适用于运动", "专为训练", "专为运动"):
            if matches_product_evidence_term(phrase, description):
                citations.insert(0, ProductEvidenceCitation(
                    item_id=str(item.item_id), source="catalog_description",
                    matched_term=phrase, quote=description,
                ))
                break
    return tuple(citations)


def select_product_evidence_candidates(
    *,
    items: Sequence[Any],
    fit_goals: Sequence[Any] | None,
    relevance_scores: Mapping[str, float] | None = None,
    per_goal_limit: int = 2,
    total_limit: int = 8,
) -> ProductEvidenceCandidateSelection:
    """Select verified items before approximate retrieval/context truncation.

    The semantic router still owns the meaning of the request. This function
    only projects its required product-verification goals onto authoritative
    catalog fields. Visual descriptions and visual hints are never considered.
    """

    scores = relevance_scores or {}
    per_goal_cap = max(1, int(per_goal_limit))
    total_cap = max(1, int(total_limit))
    groups: list[ProductEvidenceCandidateGroup] = []
    selected_ids: list[str] = []
    unresolved: list[str] = []
    for goal_index, goal in _parsed_product_goals(fit_goals, strict=False):
        requirement_id = f"fit_goal_{goal_index + 1}"
        matched: list[tuple[Any, tuple[ProductEvidenceCitation, ...]]] = []
        for item in items:
            citations = _item_goal_citations(item, goal)
            if citations:
                matched.append((item, citations))
        matched.sort(
            key=lambda row: (
                float(scores.get(str(getattr(row[0], "item_id", "")), 0.0)),
                len({citation.matched_term.casefold() for citation in row[1]}),
                len(row[1]),
                str(getattr(row[0], "item_id", "")),
            ),
            reverse=True,
        )
        chosen = matched[:per_goal_cap]
        group_ids = tuple(
            str(getattr(item, "item_id", ""))
            for item, _ in chosen
            if str(getattr(item, "item_id", ""))
        )
        evidence = tuple(
            citation
            for _, citations in chosen
            for citation in citations
        )[:8]
        if not group_ids:
            unresolved.append(requirement_id)
        groups.append(ProductEvidenceCandidateGroup(
            requirement_id=requirement_id,
            source_text=goal.source_text,
            slot=goal.slot,
            status="supported" if group_ids else "unknown",
            item_ids=group_ids,
            evidence=evidence,
        ))
        for item_id in group_ids:
            if item_id not in selected_ids and len(selected_ids) < total_cap:
                selected_ids.append(item_id)
    return ProductEvidenceCandidateSelection(
        groups=tuple(groups),
        item_ids=tuple(selected_ids),
        unresolved_requirement_ids=tuple(unresolved),
    )


def visible_product_evidence(
    items: Sequence[Any], fit_goals: Sequence[Any], original: ProductEvidenceRuntimeContext,
) -> ProductEvidenceRuntimeContext | None:
    """Recheck the final visible snapshots with the Critic's catalog-only matcher."""
    parsed = _parsed_product_goals(fit_goals, strict=True)
    if len(parsed) != len(original.groups):
        return None
    groups = []
    visible = []
    for (index, goal), group in zip(parsed, original.groups):
        if (group.requirement_id != f"fit_goal_{index + 1}" or group.slot != goal.slot
                or group.source_text != goal.source_text):
            return None
        citations = {}
        for item in items:
            matches = _item_goal_citations(item, goal)
            if matches:
                citations[item.item_id] = matches[0]
        # Keep the retrieval order for previously selected items.
        ids = tuple(dict.fromkeys([uid for uid in group.item_ids if uid in citations] + list(citations)))
        groups.append(group.model_copy(update={
            "status": "supported" if ids else "unknown", "item_ids": ids,
            "evidence": tuple(citations[uid] for uid in ids),
        }))
        visible.extend(ids)
    return ProductEvidenceRuntimeContext(
        groups=tuple(groups), pinned_item_ids=original.pinned_item_ids,
        visible_item_ids=tuple(dict.fromkeys(visible)),
        unresolved_requirement_ids=tuple(g.requirement_id for g in groups if not g.item_ids),
    )


def build_candidate_evidence_matrix(
    *,
    candidate_index: int,
    items: Sequence[Any],
    fit_goals: Sequence[Any] | None,
    requirements: Sequence[str],
    legacy_outfit_scope: bool = False,
) -> CandidateEvidenceMatrix:
    """Resolve required product goals from catalog evidence only.

    The explicit legacy option preserves frozen benchmark v1 manifests only;
    live routing, retrieval and review never enable unbound outfit evidence.
    """

    rows: list[RequirementEvidenceRow] = []
    for goal_position, goal in _parsed_product_goals(fit_goals, strict=True):
        index = _requirement_index(requirements, goal.source_text)
        if index is None:
            # A frozen row must bind to the same requirement index the Critic
            # sees.  Unbound rows remain outside the scoring protocol.
            continue
        candidates = [
            item for item in items
            if goal.slot == "outfit" or infer_slot(str(getattr(item, "item_type", ""))) == goal.slot
        ]
        citations = [
            citation
            for item in candidates
            for citation in _item_goal_citations(item, goal, legacy_outfit_scope=legacy_outfit_scope)
        ]
        item_ids = tuple(dict.fromkeys(citation.item_id for citation in citations if citation.item_id))
        rows.append(RequirementEvidenceRow(
            requirement_index=index,
            requirement_id=f"fit_goal_{goal_position + 1}",
            source_text=goal.source_text,
            slot=goal.slot,
            status="supported" if citations else "unknown",
            item_ids=item_ids,
            evidence=tuple(citations[:8]),
        ))
    grouped: dict[int, list[RequirementEvidenceRow]] = {}
    for row in rows:
        grouped.setdefault(row.requirement_index, []).append(row)
    merged: list[RequirementEvidenceRow] = []
    for index in sorted(grouped):
        group = grouped[index]
        citations = tuple(citation for row in group for citation in row.evidence)[:8]
        item_ids = tuple(dict.fromkeys(
            item_id for row in group for item_id in row.item_ids if item_id
        ))
        slots = {row.slot for row in group}
        merged.append(RequirementEvidenceRow(
            requirement_index=index,
            requirement_id="+".join(row.requirement_id for row in group),
            source_text=group[0].source_text,
            slot=next(iter(slots)) if len(slots) == 1 else "outfit",
            status="supported" if all(row.status == "supported" for row in group) else "unknown",
            item_ids=item_ids,
            evidence=citations,
        ))
    return CandidateEvidenceMatrix(candidate_index=candidate_index, rows=tuple(merged))


__all__ = [
    "CandidateEvidenceMatrix",
    "ProductEvidenceCandidateGroup",
    "ProductEvidenceCandidateSelection",
    "ProductEvidenceCitation",
    "ProductEvidenceRuntimeContext",
    "RequirementEvidenceRow",
    "build_candidate_evidence_matrix",
    "select_product_evidence_candidates",
    "visible_product_evidence",
]
