"""Deterministic candidate-capacity audit for Benchmark v1 wardrobe snapshots."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from typing import Any, Mapping

from styleforge.core.categories import infer_slot


_ANCHOR_CORE_TEMPLATES: dict[str, tuple[tuple[str, ...], ...]] = {
    "top": (("bottom", "footwear"),),
    "bottom": (("top", "footwear"),),
    "one_piece": (("footwear",),),
    "footwear": (("top", "bottom"), ("one_piece",)),
    "outerwear": (("top", "bottom", "footwear"), ("one_piece", "footwear")),
    "bag": (("top", "bottom", "footwear"), ("one_piece", "footwear")),
    "accessory": (("top", "bottom", "footwear"), ("one_piece", "footwear")),
}


@dataclass(frozen=True)
class CandidateCapacityAudit:
    case_id: str
    task_type: str
    status: str
    target_count: int
    core_signature_count: int
    item_set_count: int
    anchor_item_key: str
    anchor_slot: str
    requires_core_diversity: bool
    issues: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _snapshot_slots(snapshot: Mapping[str, Any]) -> dict[str, list[str]]:
    slots: dict[str, list[str]] = {}
    for item in snapshot.get("items") or ():
        key = str(item.get("item_key") or "")
        slot = infer_slot(str(item.get("item_type") or ""))
        if key:
            slots.setdefault(slot, []).append(key)
    return slots


def _item_advice_capacity(
    case: Mapping[str, Any],
    snapshot: Mapping[str, Any],
) -> tuple[int, int, str, str]:
    execution = case.get("execution_input") or {}
    anchor_key = str(execution.get("anchor_item_key") or "")
    items = {
        str(item.get("item_key") or ""): item
        for item in snapshot.get("items") or ()
    }
    anchor = items.get(anchor_key) or {}
    anchor_slot = infer_slot(str(anchor.get("item_type") or "")) if anchor else ""
    templates = _ANCHOR_CORE_TEMPLATES.get(anchor_slot, ())
    by_slot = _snapshot_slots(snapshot)
    core_signatures: set[tuple[str, ...]] = set()
    item_sets: set[tuple[str, ...]] = set()
    optional_keys = [
        key
        for slot in ("outerwear", "bag", "accessory")
        for key in by_slot.get(slot, ())
        if key != anchor_key
    ]
    for template in templates:
        pools = [
            [key for key in by_slot.get(slot, ()) if key != anchor_key]
            for slot in template
        ]
        if any(not pool for pool in pools):
            continue
        for selected in product(*pools):
            core = tuple(sorted((anchor_key, *selected)))
            core_signatures.add(core)
            item_sets.add(core)
            for optional in optional_keys:
                item_sets.add(tuple(sorted((*core, optional))))
    return len(core_signatures), len(item_sets), anchor_key, anchor_slot


def _recommend_capacity(snapshot: Mapping[str, Any]) -> tuple[int, int]:
    by_slot = _snapshot_slots(snapshot)
    core_signatures: set[tuple[str, ...]] = set()
    for plan in (("top", "bottom", "footwear"), ("one_piece", "footwear")):
        pools = [by_slot.get(slot, ()) for slot in plan]
        if any(not pool for pool in pools):
            continue
        core_signatures.update(tuple(sorted(selected)) for selected in product(*pools))
    return len(core_signatures), len(core_signatures)


def audit_candidate_capacity(
    case: Mapping[str, Any],
    snapshot: Mapping[str, Any],
) -> CandidateCapacityAudit:
    """Audit whether a frozen wardrobe can support the declared candidate slate."""
    case_id = str(case.get("case_id") or "")
    task_type = str(case.get("task_type") or "")
    target = int((case.get("output_contract") or {}).get("required_candidate_count") or 0)
    forbidden_codes = {
        str(assertion.get("code") or "")
        for assertion in (case.get("oracle") or {}).get("must_not") or ()
    }
    requires_core_diversity = "returns_duplicate_slates" in forbidden_codes
    allowed_outcomes = {
        str(value) for value in (case.get("oracle") or {}).get("allowed_outcomes") or ()
    }
    expects_completion = "completed" in allowed_outcomes
    anchor_key = ""
    anchor_slot = ""
    if target <= 1 or task_type not in {"item_advice", "outfit_recommend"}:
        return CandidateCapacityAudit(
            case_id=case_id,
            task_type=task_type,
            status="not_applicable",
            target_count=target,
            core_signature_count=0,
            item_set_count=0,
            anchor_item_key="",
            anchor_slot="",
            requires_core_diversity=requires_core_diversity,
            issues=(),
        )
    if task_type == "item_advice":
        core_count, item_set_count, anchor_key, anchor_slot = _item_advice_capacity(
            case, snapshot
        )
    else:
        core_count, item_set_count = _recommend_capacity(snapshot)
    issues: list[str] = []
    if item_set_count < target:
        issues.append(f"item_set_capacity:{item_set_count}/{target}")
    if requires_core_diversity and core_count < target:
        issues.append(f"core_signature_capacity:{core_count}/{target}")
    if not expects_completion:
        status = "expected_infeasible"
        issues = []
    else:
        status = "sufficient" if not issues else "insufficient"
    return CandidateCapacityAudit(
        case_id=case_id,
        task_type=task_type,
        status=status,
        target_count=target,
        core_signature_count=core_count,
        item_set_count=item_set_count,
        anchor_item_key=anchor_key,
        anchor_slot=anchor_slot,
        requires_core_diversity=requires_core_diversity,
        issues=tuple(issues),
    )


__all__ = ["CandidateCapacityAudit", "audit_candidate_capacity"]
