"""Compare legal replacements in the context of the unchanged outfit."""

from __future__ import annotations

import re
from typing import Any

from styleforge.agentic.intent_constraints import desired_features_for_request, item_feature_evidence
from styleforge.core.categories import infer_slot
from styleforge.orchestration.semantic_constraints import product_verification_issues
from styleforge.services.requirement_evidence import select_product_evidence_candidates


_PUBLIC_TERMS = {
    "cushion": "缓震", "cushioning": "缓震", "cushioned": "缓震", "缓震": "缓震",
    "support": "支撑", "supportive": "支撑", "arch support": "足弓支撑",
    "waterproof": "防水", "non-slip": "防滑", "slip resistant": "防滑",
    "wool": "羊毛", "cashmere": "羊绒", "fleece": "绒面保暖材料",
    "insulated": "保温层", "insulation": "保温层", "lightweight": "轻量设计",
}


def replacement_evidence_note(items: list[Any], goals: list[Any]) -> str:
    """Describe catalog matches without relaying model prose or claiming a personal fit."""
    if len(items) != 1 or not goals:
        return ""
    selection = select_product_evidence_candidates(items=items, fit_goals=goals)
    labels = list(dict.fromkeys(
        label for group in selection.groups for citation in group.evidence
        if (label := _PUBLIC_TERMS.get(citation.matched_term.casefold()))
    ))
    if not labels:
        return ""
    note = "新单品的商品说明提到了" + "和".join(labels[:2]) + "。"
    if infer_slot(items[0].item_type) == "footwear" and {"缓震", "支撑", "足弓支撑"}.intersection(labels):
        note += "建议试穿时留意脚跟是否贴合、前掌是否受压。"
    return note


def evidence_shortlist(candidates: list[Any], slots: list[str], goals: list[Any]) -> list[Any]:
    """Restrict only the requested slot when a complete catalog match exists."""
    if len(slots) != 1 or not goals:
        return candidates
    slot = slots[0]
    selection = select_product_evidence_candidates(
        items=candidates, fit_goals=goals, per_goal_limit=len(candidates),
    )
    # Use the same catalog-only citations as the Critic, before prompt truncation.
    groups = [set(group.item_ids) for group in selection.groups if group.slot == slot]
    if not groups:
        return candidates
    matches = set.intersection(*groups)
    if not matches:
        return candidates
    return [item for item in candidates
            if infer_slot(item.item_type) != slot or item.item_id in matches]


def rank_replacements(
    candidates: list[Any], original: list[Any], slots: list[str], request: str, goals: list[Any],
) -> list[Any]:
    """Reorder within a single changed slot only. Keep all other retrieval positions."""
    if len(slots) != 1 or not original:
        return candidates
    slot = slots[0]
    previous = [item for item in original if infer_slot(item.item_type) == slot]
    if len(previous) != 1:
        return candidates
    fixed = [item for item in original if item.item_id != previous[0].item_id]
    wanted = desired_features_for_request(request)
    lighter = bool(re.search(r"轻便|轻一|轻薄|太重|不显厚|别太厚|不要太厚|有点厚|别太闷", request))
    softer = slot == "outerwear" and bool(re.search(r"别.*棱角|太强势|柔和|柔软|垂坠", request))
    if re.search(r"(?:不想|不要|别|不需要)(?:太)?(?:轻薄|轻便)|太轻了", request):
        lighter = False
    standing = slot == "footwear" and bool(re.search(r"走路|步行|久站|站很久|站不住|站一整天", request))
    if standing:
        wanted.update({"comfortable", "cushioned"})
    if re.search(r"不[要用必]?太?正式", request):
        wanted.discard("formal")
    if not (wanted or goals or lighter or softer):
        return candidates
    # Don't let a fixed waterproof jacket satisfy a goal for replacement shoes.
    local = {"waterproof", "non_slip", "comfortable", "cushioned", "breathable"}
    fixed_features = set().union(*(item_feature_evidence(item) for item in fixed)) - local
    colors = {item.color.casefold() for item in fixed if item.color and item.color.casefold() != "unknown"}

    def signals(item: Any) -> tuple[set[int], int, set[str]]:
        # These are ranking cues only. Only the catalog verifier can substantiate claims.
        text = f"{item.name} {item.description}".casefold()
        features = item_feature_evidence(item)
        weight = 0
        if lighter:
            weight = 2 * int(bool(re.search(r"轻量|轻盈|轻薄|light[- ]?weight", text)))
            if not weight and slot == "outerwear" and re.search(r"\b(linen|chiffon|silk organza)\b|亚麻|雪纺", text):
                weight = 1
            if re.search(r"not (?:a )?light[- ]?weight|不轻薄|并非轻量", text):
                weight = 0
            bulk = r"厚重|加厚|heavyweight|heavy-duty|sherpa|puffer|padded parka|fur[- ]lined"
            visual = getattr(item, "visual_description", "") or ""
            weight -= int(bool(re.search(bulk, text) or (
                slot == "outerwear" and re.search(r"内衬毛皮|毛皮内衬|加厚|羽绒", visual)
            )))
        if softer:
            weight += int(bool(re.search(r"垂坠|柔软|\b(draped|flowy|slouchy|unstructured)\b", text)))
        return (
            {i for i, goal in enumerate(goals) if product_verification_issues([*fixed, item], [goal])},
            weight,
            wanted & (fixed_features | features),
        )

    old_missing, old_weight, old_coverage = signals(previous[0])

    def rank(item: Any) -> tuple[int, ...]:
        missing, weight, coverage = signals(item)
        # A newly satisfied request must not silently replace an already
        # satisfied one. Compare the actual goal sets, not just their sizes.
        lost = old_coverage - coverage
        gained = coverage - old_coverage
        weight_gain = weight - old_weight
        # Colour may break a tie between improvements. When evidence is
        # inconclusive, preserve retrieval order instead of implying a gain.
        improved = bool(gained or old_missing - missing or weight > max(0, old_weight))
        return (
            -len(missing),
            -len(missing - old_missing),
            # Two comfort cues must not displace the only rain protection.
            int(slot == "footwear" and "waterproof" in coverage),
            -int(standing and "high_heels" in item_feature_evidence(item)),
            -len(lost) - int(weight_gain < 0),
            len(gained) + int(weight_gain > 0),
            weight_gain,
            int(improved and len(colors) >= 3 and (item.color or "").casefold() in colors),
        )

    positions = [i for i, item in enumerate(candidates) if infer_slot(item.item_type) == slot]
    if len(positions) < 2:
        return candidates
    result = list(candidates)
    ordered = sorted((candidates[i] for i in positions), key=rank, reverse=True)
    for i, item in zip(positions, ordered):
        result[i] = item
    return result
