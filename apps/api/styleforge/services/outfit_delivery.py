"""Shared outfit identity, delivery filtering and color-conflict policy."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
import re
from typing import Any
from uuid import uuid4

from styleforge.tools.extension_items import COLOR_ALIASES


COLOR_CONFLICT_USAGE = (
    "这件单品的目录颜色与图片识别结果不一致，先参考款式，配色请以实物为准。"
)
COLOR_CONFLICT_NOTICE_PREFIX = "颜色待核对"


def new_outfit_id(prefix: str = "look") -> str:
    """Allocate an opaque server-owned ID; callers never trust model IDs."""
    return f"{prefix}-{uuid4().hex}"


def new_revision_outfit_id() -> str:
    """Allocate a fresh ID for one generated revision."""
    return new_outfit_id("look")


def ensure_unique_outfit_ids(
    outfits: Iterable[dict[str, Any]],
    *,
    prefix: str = "look",
    force: bool = False,
) -> None:
    """Replace missing, model-supplied or duplicate IDs in one response slate."""
    seen: set[str] = set()
    for outfit in outfits:
        current = str(outfit.get("outfit_id") or "")
        if force or not current or current in seen:
            current = new_outfit_id(prefix)
            outfit["outfit_id"] = current
        seen.add(current)


def is_constraint_safe_degraded_candidate(entry: Mapping[str, Any]) -> bool:
    """Allow a rejected candidate as degraded delivery only after safe review."""
    assessment = entry.get("_review_assessment") or entry.get("review_assessment")
    return bool(
        entry.get("_review_fact_status") == "verified"
        and isinstance(assessment, Mapping)
        and assessment.get("protocol_status", "valid") == "valid"
        and assessment.get("constraint_status") in (
            {"satisfied", "unknown"}
            if entry.get("_only_product_evidence_missing") is True
            or entry.get("_only_visible_comfort_unknown") is True
            else {"satisfied"}
        )
    )


def normalize_review_delivery(outfit: dict[str, Any]) -> bool:
    """Normalize one reviewed outfit and return whether it may be shown.

    ``STAGED`` and ``approved`` are strict deliverables. A rejected candidate
    is retained only when its deterministic review proves constraints safe; it
    is then explicitly marked as degraded and carries its own reason.
    """
    review_status = str(outfit.get("review_status") or "")
    acceptance = str(outfit.get("acceptance_status") or "")
    tier = str(outfit.get("delivery_tier") or "")
    if acceptance == "STAGED" or review_status == "approved" or tier == "strict_pass":
        outfit["acceptance_status"] = "STAGED"
        outfit["delivery_tier"] = "strict_pass"
        return True
    if acceptance == "DEGRADED_ACCEPTED" or tier == "degraded_usable":
        reason = str(
            outfit.get("degraded_reason")
            or outfit.get("review_feedback")
            or outfit.get("reasoning")
            or ""
        ).strip()
        if not reason:
            return False
        outfit["acceptance_status"] = "DEGRADED_ACCEPTED"
        outfit["delivery_tier"] = "degraded_usable"
        outfit["degraded_reason"] = reason
        return True
    if review_status == "rejected" and is_constraint_safe_degraded_candidate(
        {**outfit, "_review_fact_status": outfit.get("_review_fact_status", "verified")}
    ):
        reason = str(
            outfit.get("review_feedback")
            or outfit.get("review_evidence")
            or "已达到可试穿条件，但仍有未满足的偏好。"
        ).strip()
        outfit.update(
            acceptance_status="DEGRADED_ACCEPTED",
            delivery_tier="degraded_usable",
            degraded_reason=reason,
        )
        return True
    return False


def filter_deliverable_outfits(
    outfits: Iterable[dict[str, Any]],
    *,
    review_required: bool = True,
) -> list[dict[str, Any]]:
    """Return deliverable records only and remove unreviewed/rejected items."""
    kept: list[dict[str, Any]] = []
    for raw in outfits:
        outfit = dict(raw)
        if review_required:
            if not normalize_review_delivery(outfit):
                continue
        kept.append(outfit)
    return kept


def finalize_batch_reasons(recommendations: list[dict[str, Any]]) -> None:
    """Keep reasons candidate-local and describe reuse only from the final slate."""
    reference = re.compile(
        r"第\s*[\d一二三四五六七八九十]+\s*(?:天|套)|"
        r"(?:方案|候选)\s*[\d一二三四五六七八九十]+|"
        r"复用|共用|另外|其他(?:方案|搭配)|"
        r"\b(?:day|outfit|candidate)\s*\d+|\breus\w*|\bshar\w*",
        re.IGNORECASE,
    )
    labels = {
        "footwear": "鞋履", "bag": "包", "bottom": "下装", "top": "上装",
        "one_piece": "连衣裙", "outerwear": "外层", "accessory": "配饰",
    }
    for index, recommendation in enumerate(recommendations, 1):
        reasons: list[str] = []
        for reason in recommendation.get("reasons") or []:
            if str(reason).startswith("本套实际使用的衣柜单品："):
                reasons.append(reason)
                continue
            sentences = [
                text.strip() for text in re.split(r"[。；;\n]", str(reason))
                if text.strip() and not reference.search(text)
                and "Agent 批量轮次后" not in text
            ]
            if sentences:
                reasons.append("；".join(sentences))
        item_ids = set(recommendation["item_ids"])
        reuse = []
        for other_index, other in enumerate(recommendations, 1):
            if index == other_index:
                continue
            shared_ids = sorted(item_ids & set(other["item_ids"]))
            if not shared_ids:
                continue
            shared_slots = sorted(
                slot for slot, item_id in recommendation.get("slot_items", {}).items()
                if item_id in shared_ids
            )
            reuse.append({"with_rank": other_index, "item_ids": shared_ids, "slots": shared_slots})
            names = "、".join(labels.get(slot, slot) for slot in shared_slots)
            reasons.append(f"与方案 {other_index} 实际复用：{names or '相同单品'}。")
        recommendation["reasons"] = reasons
        recommendation["outfit_set_context"] = {"rank": index, "reuse": reuse}


def _value(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(name, default)
    return getattr(item, name, default)


def _color_aliases(color: str) -> set[str]:
    key = (color or "").strip().casefold()
    words = {key} if key else set()
    for canonical, aliases in COLOR_ALIASES:
        if key in {canonical, *aliases}:
            words.update(aliases)
            words.add(canonical)
    return {word for word in words if word}


def _conflict_color_pattern(items: Iterable[Any]) -> re.Pattern[str] | None:
    words: set[str] = set()
    for item in items:
        if _value(item, "color_conflict", False):
            words.update(_color_aliases(str(_value(item, "color", "") or "")))
    if not words:
        return None
    return re.compile(
        "|".join(re.escape(word) for word in sorted(words, key=len, reverse=True)),
        re.IGNORECASE,
    )


def sanitize_conflicting_color_text(text: str, items: Iterable[Any]) -> str:
    """Drop color-dependent prose when that color is contradictory evidence."""
    source = str(text or "")
    pattern = _conflict_color_pattern(items)
    if not source or pattern is None:
        return source
    kept = [
        clause for clause in re.split(r"(?<=[。；;\n])", source)
        if clause.strip() and not pattern.search(clause)
    ]
    return "".join(kept).strip()


def annotate_outfit_color_conflicts(
    outfit: dict[str, Any],
    items: Iterable[Any],
) -> dict[str, Any]:
    """Expose item-level notices and remove color claims contradicted by VLM."""
    item_list = list(items)
    conflicts = [
        item for item in item_list
        if _value(item, "color_conflict", False)
    ]
    if not conflicts:
        return outfit
    ids = list(dict.fromkeys(
        str(_value(item, "item_id", "") or "") for item in conflicts
        if _value(item, "item_id", "")
    ))
    usage = dict(outfit.get("item_usage") or {})
    for item in conflicts:
        item_id = str(_value(item, "item_id", "") or "")
        if item_id:
            usage[item_id] = COLOR_CONFLICT_USAGE
    outfit["color_conflict_item_ids"] = ids
    outfit["item_usage"] = usage
    for field in ("reasoning", "reasons", "degraded_reason", "feedback"):
        value = outfit.get(field)
        if isinstance(value, str):
            outfit[field] = sanitize_conflicting_color_text(value, conflicts)
        elif isinstance(value, list):
            outfit[field] = [
                sanitize_conflicting_color_text(str(item), conflicts)
                if isinstance(item, str) else deepcopy(item)
                for item in value
            ]
            outfit[field] = [item for item in outfit[field] if item != ""]
    notice = (
        COLOR_CONFLICT_NOTICE_PREFIX + "："
        + "、".join(
            str(_value(item, "name", "") or _value(item, "item_id", "单品"))
            for item in conflicts
        )
        + "的目录颜色与图片识别不一致，配色请核对实物。"
    )
    if "reasons" in outfit and notice not in outfit["reasons"]:
        outfit["reasons"].append(notice)
    return outfit


def annotate_result_color_conflicts(result: dict[str, Any]) -> dict[str, Any]:
    """Annotate item cards and outfit prose across one task result."""
    def walk(value: Any) -> None:
        if isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, dict):
            if value.get("item_id") and value.get("color_conflict"):
                value["usage"] = COLOR_CONFLICT_USAGE
            for key, child in value.items():
                if key not in {"item_usage"}:
                    walk(child)

    walk(result)
    cards = [
        value for value in _walk_dicts(result)
        if value.get("item_id") and "item_type" in value
    ]
    for outfit in _outfit_records(result):
        ids = {str(value) for value in outfit.get("item_ids") or []}
        annotate_outfit_color_conflicts(outfit, [card for card in cards if card.get("item_id") in ids])
    conflicts = [card for card in cards if card.get("color_conflict")]
    for key in ("summary", "message", "recommendation_text", "scenario_assessment"):
        if isinstance(result.get(key), str):
            result[key] = sanitize_conflicting_color_text(result[key], conflicts)
    return result


def finalize_task_result(task_type: str, result: dict[str, Any]) -> dict[str, Any]:
    """Apply server IDs, review filtering and color notices at the public boundary."""
    finalized = deepcopy(result)
    annotate_result_color_conflicts(finalized)
    if task_type == "outfit_recommend":
        structured = finalized.get("structured_result")
        target = structured if isinstance(structured, dict) else finalized
        recommendations = target.get("recommendations")
        if isinstance(recommendations, list):
            original_count = len(recommendations)
            kept = filter_deliverable_outfits(recommendations, review_required=True)
            ensure_unique_outfit_ids(kept, prefix="look")
            target["recommendations"] = kept
            if isinstance(structured, dict):
                finalized["recommendations"] = kept
            if len(kept) < original_count:
                finalized["message"] = (
                    f"已返回 {len(kept)} 套通过审核的搭配方案；"
                    "未通过审核的候选不再展示。"
                )
            if not kept and finalized.get("status") == "completed":
                finalized["status"] = "infeasible"
                finalized["message"] = "当前没有通过审核的可交付搭配，请补充条件或重试。"
    elif task_type == "outfit_modify":
        alternatives = finalized.get("alternatives")
        if isinstance(alternatives, list):
            original_count = len(alternatives)
            kept = filter_deliverable_outfits(alternatives, review_required=True)
            ensure_unique_outfit_ids(kept, prefix="look")
            finalized["alternatives"] = kept
            if kept:
                finalized["current_outfit_id"] = str(kept[0].get("outfit_id") or "")
                strict_count = sum(row.get("delivery_tier") == "strict_pass" for row in kept)
                finalized["strict_alternative_count"] = strict_count
                finalized["usable_alternative_count"] = len(kept)
                finalized["delivery_status"] = "strict" if strict_count else "degraded_usable"
                if len(kept) < original_count:
                    finalized["message"] = f"已保留 {len(kept)} 套通过审核的修改方案。"
            elif finalized.get("status") == "completed":
                finalized["status"] = "infeasible"
                finalized["current_outfit_id"] = ""
                finalized["message"] = "没有通过审核的可交付修改方案，当前搭配保持不变。"
    elif task_type == "item_advice":
        samples = finalized.get("sample_outfits")
        if isinstance(samples, list):
            original_count = len(samples)
            kept = filter_deliverable_outfits(samples, review_required=True)
            ensure_unique_outfit_ids(kept, prefix="look", force=True)
            finalized["sample_outfits"] = kept
            if len(kept) < original_count and isinstance(finalized.get("summary"), str):
                finalized["summary"] = re.sub(
                    r"共\s*\d+\s*套", f"共 {len(kept)} 套", finalized["summary"]
                )
            selection = finalized.get("candidate_selection")
            if isinstance(selection, dict):
                selection["returned_count"] = len(kept)
                selection["approved_returned_count"] = sum(
                    row.get("delivery_tier") == "strict_pass" for row in kept
                )
            if not kept and finalized.get("status") == "completed":
                finalized["status"] = "infeasible"
                finalized["review_status"] = "unavailable"
                finalized["summary"] = "当前衣橱没有通过审核且可交付的搭配示例。"
            elif samples:
                finalized["review_status"] = (
                    "completed" if all(row.get("delivery_tier") == "strict_pass" for row in kept)
                    else "partial"
                )
    elif task_type in {"style_advice", "wardrobe_compatibility"}:
        samples = finalized.get("sample_outfits")
        if isinstance(samples, list):
            ensure_unique_outfit_ids(samples, prefix="look", force=True)
    return finalized


def _walk_dicts(value: Any):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_dicts(child)


def _outfit_records(result: Mapping[str, Any]):
    structured = result.get("structured_result")
    lists = []
    if isinstance(structured, Mapping):
        lists.append(structured.get("recommendations"))
    lists.extend((result.get("recommendations"), result.get("alternatives"), result.get("sample_outfits")))
    seen: set[int] = set()
    for values in lists:
        if not isinstance(values, list):
            continue
        for outfit in values:
            if isinstance(outfit, dict) and id(outfit) not in seen:
                seen.add(id(outfit))
                yield outfit
