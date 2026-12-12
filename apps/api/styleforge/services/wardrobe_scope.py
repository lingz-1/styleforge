"""Inventory counts and bounded, garment-diverse evidence selection."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from typing import Any, Sequence

from styleforge.core.categories import infer_slot


def garment_group(item: Any) -> tuple[str, str]:
    """Use existing taxonomy, not request words or inferred functional labels."""
    attributes = getattr(item, "attributes", {}) or {}
    if not isinstance(attributes, dict):
        attributes = {}
    wrapper = attributes.get("vision_analysis", {})
    visual = wrapper.get("attributes", {}) if isinstance(wrapper, dict) and wrapper else attributes
    if not isinstance(visual, dict):
        visual = {}
    try:
        confidence = float(visual.get("confidence") or 0)
    except (TypeError, ValueError):
        confidence = 0.0
    subtype = str(visual.get("subtype") or visual.get("raw_vision_type") or visual.get("item_type") or "") if confidence >= .7 else ""
    return str(item.item_type), subtype


def diverse_items(items: Sequence[Any], limit: int, *, pinned_ids: Sequence[str] = ()) -> list[Any]:
    """Preserve ranked order inside groups and round-robin garment families."""
    if limit <= 0:
        return []
    unique = {str(item.item_id): item for item in items}
    selected = [unique.pop(str(uid)) for uid in dict.fromkeys(pinned_ids) if str(uid) in unique][:limit]
    groups: dict[tuple[str, str, str], deque[Any]] = defaultdict(deque)
    for item in unique.values():
        groups[(infer_slot(item.item_type), *garment_group(item))].append(item)
    # Alternate slots before taking another family in a populous category.
    families: dict[str, list[deque[Any]]] = defaultdict(list)
    for (slot, _, _), values in groups.items():
        families[slot].append(values)
    family_count = max((len(values) for values in families.values()), default=0)
    while len(selected) < limit:
        progressed = False
        # Sweep all families before checking progress. An empty earlier family
        # must never reset the cursor and starve a populated later family.
        for depth in range(family_count):
            for slot_families in families.values():
                if depth < len(slot_families):
                    values = slot_families[depth]
                    if values:
                        selected.append(values.popleft())
                        progressed = True
                        if len(selected) == limit:
                            return selected
        if not progressed:
            break
    return selected


def inventory_scope(items: Sequence[Any], visible_ids: Sequence[str]) -> dict[str, Any]:
    ids = {str(item.item_id) for item in items}
    visible = ids & set(visible_ids)
    return {"inventory_item_count": len(ids), "visible_item_count": len(visible),
            "visible_is_complete_inventory": visible == ids,
            "inventory_slot_counts": dict(Counter(infer_slot(item.item_type) for item in items)),
            "inventory_type_counts": dict(Counter(item.item_type for item in items)),
            "inventory_garment_counts": dict(Counter(":".join(garment_group(item)) for item in items)),
            "scope_rule": "Counts describe the complete wardrobe; item cards are a bounded sample, never evidence of absence."}
