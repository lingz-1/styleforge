"""Conservative feasibility audit for wardrobe-quality fixtures.

This is not a style scorer.  It answers the narrower question that must be
settled before judging recommendation quality: can the frozen wardrobe form
the requested number of structurally complete outfits while satisfying the
request's deterministic feature requirements?
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache

from evals.quality_benchmark import QualityBenchmarkCase
from evals.wardrobe_fixtures import WardrobeFixture, fixture_item_id
from styleforge.agentic.intent_constraints import (
    FeatureRequirement,
    cold_weather_item_conflict,
    explicit_feature_requirements,
    item_feature_evidence,
)
from styleforge.core.categories import infer_slot


@dataclass(frozen=True)
class FixtureFeasibilityAudit:
    status: str
    target_outfit_count: int
    feasible_outfit_count: int
    capacity_capped: bool
    slot_plans: tuple[tuple[str, ...], ...]
    evidence_requirements: tuple[str, ...]
    unmet_constraints: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _slot_plans(case: QualityBenchmarkCase) -> tuple[tuple[str, ...], ...]:
    alternatives = case.required_slot_alternatives or ((),)
    plans: set[tuple[str, ...]] = set()
    for alternative in alternatives:
        required = set(case.required_slots) | set(alternative)
        if "one_piece" in required:
            cores = (required | {"footwear"},)
        elif {"top", "bottom"} & required:
            cores = (required | {"top", "bottom", "footwear"},)
        else:
            cores = (
                required | {"one_piece", "footwear"},
                required | {"top", "bottom", "footwear"},
            )
        plans.update(tuple(sorted(plan)) for plan in cores)
    return tuple(sorted(plans))


def _requirement_label(requirement: FeatureRequirement) -> str:
    prefix = f"{requirement.slot}:" if requirement.slot else ""
    return f"{prefix}{requirement.feature}"


def _matches_requirements(
    selected: tuple[object, ...],
    requirements: tuple[FeatureRequirement, ...],
) -> bool:
    by_slot = {infer_slot(str(getattr(item, "item_type", ""))): item for item in selected}
    all_features = set().union(*(item_feature_evidence(item) for item in selected))
    for requirement in requirements:
        if requirement.slot:
            item = by_slot.get(requirement.slot)
            present = bool(item and requirement.feature in item_feature_evidence(item))
        else:
            present = requirement.feature in all_features
        if present == requirement.prohibited:
            return False
    return True


def audit_fixture_feasibility(
    case: QualityBenchmarkCase,
    fixture: WardrobeFixture,
) -> FixtureFeasibilityAudit:
    """Return a capped, deterministic capacity audit for one benchmark case."""

    target = max(1, case.max_results)
    if case.expected_route not in {"outfit_recommend", "item_advice"}:
        return FixtureFeasibilityAudit(
            status="not_applicable",
            target_outfit_count=target,
            feasible_outfit_count=0,
            capacity_capped=False,
            slot_plans=(),
            evidence_requirements=(),
            unmet_constraints=(),
        )

    requirements = list(explicit_feature_requirements(case.request))
    for feature in case.required_features:
        requirement = FeatureRequirement(feature=feature, reason="benchmark_required_feature")
        if requirement not in requirements:
            requirements.append(requirement)
    requirement_tuple = tuple(requirements)

    required_ids = {fixture_item_id(key) for key in case.required_item_keys}
    forbidden_ids = {fixture_item_id(key) for key in case.forbidden_item_keys}
    items = tuple(item for item in fixture.items if item.item_id not in forbidden_ids)
    by_slot: dict[str, list[object]] = {}
    for item in items:
        by_slot.setdefault(infer_slot(item.item_type), []).append(item)

    plans = []
    for base_plan in _slot_plans(case):
        expanded = set(base_plan)
        expanded.update(
            infer_slot(item.item_type) for item in items if item.item_id in required_ids
        )
        plans.append(tuple(sorted(expanded)))
    slot_plans = tuple(sorted(set(plans)))

    features_by_id = {str(item.item_id): item_feature_evidence(item) for item in items}
    required_by_slot: dict[str, set[str]] = {}
    for item in items:
        if item.item_id in required_ids:
            required_by_slot.setdefault(infer_slot(item.item_type), set()).add(item.item_id)
    global_positive = tuple(sorted({r.feature for r in requirement_tuple if not r.slot and not r.prohibited}))
    positive_bits = {feature: 1 << index for index, feature in enumerate(global_positive)}
    required_mask = (1 << len(global_positive)) - 1
    global_prohibited = {r.feature for r in requirement_tuple if not r.slot and r.prohibited}
    eligible_by_slot: dict[str, list[object]] = {}
    for slot, pool in by_slot.items():
        constraints = [r for r in requirement_tuple if r.slot == slot]
        eligible_by_slot[slot] = [item for item in pool
                                 if not cold_weather_item_conflict(case.request, item)
                                 and not global_prohibited.intersection(features_by_id[item.item_id])
                                 and all((r.feature in features_by_id[item.item_id]) != r.prohibited
                                         for r in constraints)
                                 and required_by_slot.get(slot, set()) <= {item.item_id}]

    count = 0
    for plan in slot_plans:
        if not required_ids <= features_by_id.keys():
            break
        if any(r.slot and not r.prohibited and r.slot not in plan for r in requirement_tuple):
            continue
        pools = [eligible_by_slot.get(slot, []) for slot in plan]
        if any(not pool for pool in pools):
            continue
        # Equivalent items share a feature mask; count multiplicities without
        # enumerating millions of irrelevant Cartesian-product combinations.
        groups = [Counter(sum(bit for feature, bit in positive_bits.items()
                              if feature in features_by_id[item.item_id]) for item in pool)
                  for pool in pools]

        @lru_cache(maxsize=None)
        def capacity(index: int, missing: int) -> int:
            if index == len(groups):
                return int(missing == 0)
            total = 0
            for mask, multiplicity in groups[index].items():
                total += multiplicity * capacity(index + 1, missing & ~mask)
                if total >= target:
                    return target
            return total

        count = min(target, count + capacity(0, required_mask))
        if count >= target:
            break

    capacity_capped = count >= target
    unmet: list[str] = []
    missing_slots = sorted(
        {
            slot
            for plan in slot_plans
            for slot in plan
            if not by_slot.get(slot)
        }
    )
    if missing_slots:
        unmet.append("missing_slots:" + ",".join(missing_slots))
    for requirement in requirement_tuple:
        candidates = (
            by_slot.get(requirement.slot, []) if requirement.slot else list(items)
        )
        feature_flags = [
            requirement.feature in item_feature_evidence(item) for item in candidates
        ]
        if requirement.prohibited and feature_flags and all(feature_flags):
            unmet.append("unavoidable_forbidden_feature:" + _requirement_label(requirement))
        elif not requirement.prohibited and not any(feature_flags):
            unmet.append("missing_feature:" + _requirement_label(requirement))
    if count < target:
        unmet.append(f"distinct_outfits:{count}/{target}")

    status = "fully_feasible" if count >= target else "partially_feasible" if count else "infeasible"
    return FixtureFeasibilityAudit(
        status=status,
        target_outfit_count=target,
        feasible_outfit_count=count,
        capacity_capped=capacity_capped,
        slot_plans=slot_plans,
        evidence_requirements=tuple(_requirement_label(value) for value in requirement_tuple),
        unmet_constraints=tuple(dict.fromkeys(unmet)),
    )


__all__ = ["FixtureFeasibilityAudit", "audit_fixture_feasibility"]
