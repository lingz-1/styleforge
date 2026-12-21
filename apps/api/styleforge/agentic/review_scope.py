"""Project activity cues without adding obligations or certifying hidden features."""

import re

from styleforge.core.categories import infer_slot


def hand_scope(request: str) -> str:
    terms = r"腾出双手|解放双手|双手(?:要|必须)?空(?:着|闲)?|双手举牌|hands[- ]free"
    actions = r"举(?:着)?(?:灯牌|应援牌|牌子|牌)"
    text = re.sub(
        rf"(?:不用|无需|不需要|不想|不会|不要|不必|不能)(?:再|长时间)?(?:{terms}|{actions})",
        "",
        request,
        flags=re.I,
    )
    if re.search(terms, text, re.I):
        return "明确要求双手空闲"
    if re.search(actions, text):
        return "有举牌活动，未据此推定必须双手空闲"
    return "未识别明确腾手要求，以原话为准"


def carry_cues(item) -> list[str]:
    catalog = f"{item.name} {getattr(item, 'description', '')}"
    visual = (
        "" if getattr(item, "color_conflict", False) else getattr(item, "visual_description", "")
    )
    patterns = (
        ("斜挎", r"斜[挎跨]|cross[- ]?body"),
        ("背包", r"双肩包|背包|backpack"),
        ("肩带", r"肩带|单肩|shoulder"),
        ("手提", r"手提|提手|手拿|clutch"),
    )
    return [
        f"{source}{label}"
        for source, text in (("目录", catalog), ("图示", visual))
        for label, pattern in patterns
        if re.search(pattern, text or "", re.I)
    ]


def review_scope(request, candidates, gaps, goals):
    requirements = []
    for raw in goals:
        goal = (
            raw if isinstance(raw, dict) else raw.model_dump() if hasattr(raw, "model_dump") else {}
        )
        if goal.get("priority") != "required":
            continue
        basis = goal.get("evidence_basis")
        source = str(goal.get("source_text") or "").strip()
        if source and source in request and basis in {"visible_assessment", "product_verification"}:
            requirements.append((source, basis))
    if not requirements and not gaps:
        return {}
    bags = {}
    for index, entry in enumerate(candidates, 1):
        for item in getattr(entry.get("outfit"), "items", None) or []:
            if infer_slot(item.item_type) == "bag":
                bags.setdefault(index, []).append(carry_cues(item) or ["未知"])
    scope = {}
    if requirements:
        scope["要求及依据"] = requirements
    if gaps:
        scope["缺少明确要求的穿脱层次"] = gaps
    if bags:
        scope["用手场景"] = hand_scope(request)
        if scope["用手场景"].startswith(("明确", "有")):
            scope["各套包款关键词"] = bags
    return scope


def decision_trace(review, errors, constraints, caveat, result):
    """Record independent signals, even if an earlier check already blocked approval."""
    checks = review.intent_checks or []
    return {
        "model_approved": review.approved,
        "protocol_valid": not errors,
        "constraints": list(constraints),
        "unknown": [c.requirement_index for c in checks if c.status == "unknown"],
        "contradicted": [c.requirement_index for c in checks if c.status == "contradicted"],
        "functional_caveat": bool(caveat),
        "final_approved": result.approved,
    }
