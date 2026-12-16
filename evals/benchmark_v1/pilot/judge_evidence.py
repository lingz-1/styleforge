"""Deterministic transport projection. Never change the underlying oracle inventory."""
import json
import re
from collections import Counter
from hashlib import sha256

PROFILE = "wardrobe-focus-v1"


def project(packet, profile=None):
    if profile is None:
        return packet
    if profile != PROFILE:
        raise ValueError("Unknown judge evidence profile")
    evidence = packet["frozen_evidence"]
    items = evidence["wardrobe_items"]
    external = [f for f in evidence["external_facts"] if f["kind"] != "wardrobe_snapshot"]
    turns = list(packet["business_turns"])
    final = packet["normalized_business_result"]
    if turns and turns[-1]["business_result"] == final:
        turns[-1] = dict(turns[-1], business_result={"$ref": "normalized_business_result"})
    body = dict(packet, business_turns=turns, frozen_evidence=dict(
        evidence, external_facts=external, wardrobe_items=[]))
    text = json.dumps(body, ensure_ascii=False).casefold()
    details, remaining = [], []
    for i in items:
        name = str(i.get("name") or "").strip().casefold()
        mentioned = str(i["item_id"]).casefold() in text or (name and name in text)
        (details if mentioned or len(items)<=40 else remaining).append(i)

    def known(i):
        return i.get("visual_inference") or {}

    scope = dict(
        profile=PROFILE, total=len(items), detailed=len(details),
        inventory_sha256=sha256(json.dumps(items,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
        item_type_counts=dict(Counter(i.get("item_type") or "unknown" for i in items)),
        category_counts=dict(Counter(i.get("main_category") or "unknown" for i in items)),
        visual_primary_color_counts=dict(Counter(known(i).get("primary_color") or "unknown" for i in items)),
        interpretation="计数覆盖全衣橱。明细只列被引用的单品。未展开不等于缺失，不能推断未验证功能。$ref 指向同一输入的最终结果。",
    )
    structured = final.get("structured_result") or {}
    broad = (packet["task_type"] in {"wardrobe_gap","wardrobe_compatibility"}
             or not details or structured.get("satisfaction_status") not in (None,"fully_satisfied")
             or bool(structured.get("unmet_constraints"))
             or re.search(r"降级|缺少|不足|无法|未确认|不满足|没有合适|替代方案|partial_delivery|fallback_explanation|infeasible|degraded",text))
    if remaining and broad:
        scope["remaining_catalog_name_and_visual_inference"] = [
            [i.get("item_type"), i.get("name"), known(i).get("description") or i.get("description")]
            for i in remaining
        ]
    body["frozen_evidence"].update(wardrobe_items=details, inventory_scope=scope)
    return body
