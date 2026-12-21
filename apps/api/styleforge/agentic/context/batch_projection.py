"""Optional batch Stylist projections. Never mutate the wardrobe or scoring state."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from styleforge.agentic.context.assembler import PromptContext
from styleforge.core.categories import infer_slot
from styleforge.services.requirement_evidence import (
    ProductEvidenceRuntimeContext,
    visible_product_evidence,
)


def _revision_items(
    context: PromptContext, items, fixed: set[str], message: str, *, conservative=False
):
    revision = context.batch_revision_context or {}
    targets = revision.get("targets") or []
    if not targets or revision.get("phase") not in (None, "revision") or len(targets) > 3:
        return items
    slots = {item.item_id: infer_slot(item.item_type) for item in items}
    if len(slots) != len(items) or not fixed <= slots.keys():
        return items
    keep = set(fixed)
    if context.product_evidence:
        keep.update(context.product_evidence.visible_item_ids)
    # Preserving an existing top still permits adding a second layer.
    editable = {"top", "outerwear"} if conservative else set()
    for target in targets:
        old = set(target.get("item_ids") or [])
        replacements = target.get("replacements") or []
        if not old or not old <= slots.keys() or not replacements:
            return items
        keep.update(old)
        changed = {row.get("slot") for row in replacements}
        preserved = target.get("preserve_item_ids_by_slot") or {}
        if changed.intersection(preserved) or any(slots[uid] in changed for uid in old & fixed):
            return items
        for slot, ids in preserved.items():
            if any(uid not in old or slots[uid] != slot for uid in ids):
                return items
        if any(
            uid not in preserved.get(slots[uid], []) for uid in old if slots[uid] not in changed
        ):
            return items
        for row in replacements:
            slot = row.get("slot")
            # A slot-level contract cannot distinguish trousers from skirts.
            if conservative and len({i.item_type for i in items if slots[i.item_id] == slot}) > 1:
                return items
            if not slot or not any(s == slot and uid not in old for uid, s in slots.items()):
                return items
            suggested = row.get("candidate_item_ids") or []
            if any(slots.get(uid) != slot for uid in suggested):
                return items
            keep.update(suggested)
            editable.add(slot)
    # Keep every card referenced outside its own line, including previous attempts,
    # accepted outfits, explicit user references and evidence citations.
    keep.update(uid for uid, slot in slots.items() if slot in editable or message.count(uid) != 1)
    return [item for item in items if item.item_id in keep]


def project_stylist(
    context: PromptContext,
    state: dict[str, Any],
    message: str,
    *,
    evidence: bool,
    revision: bool,
    conservative: bool = False,
) -> tuple[PromptContext, dict[str, int]]:
    facts = context.environment_facts
    items = getattr(facts, "request_candidates", None) or []
    if not items:
        return context, {}
    stats = {}
    if evidence and context.product_evidence is not None and context.product_evidence.groups:
        original = context.product_evidence
        updated = visible_product_evidence(items, context.semantic_fit_goals, original)
        if updated is not None:
            old = _pairs(original)
            new = _pairs(updated)
            stats.update(evidence_added=len(new - old), evidence_removed=len(old - new))
            if old != new:
                context = replace(context, product_evidence=updated)
    if revision and context.batch_revision_context:
        fixed = set(state.get("fixed_item_ids") or [])
        fixed.update(state.get("current_item_ids") or [])
        if state.get("confirmed_anchor_id"):
            fixed.add(state["confirmed_anchor_id"])
        kept = _revision_items(context, items, fixed, message, conservative=conservative)
        stats.update(cards_before=len(items), cards_after=len(kept))
        if len(kept) < len(items):
            context = replace(
                context,
                environment_facts=facts.model_copy(update={"request_candidates": kept}),
            )
    return context, stats


def _pairs(evidence: ProductEvidenceRuntimeContext):
    visible = set(evidence.visible_item_ids)
    return {
        (group.requirement_id, uid)
        for group in evidence.groups
        for uid in group.item_ids
        if uid in visible
    }
