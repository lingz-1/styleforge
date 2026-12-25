"""Agent 1 tools: resolve task intent and retrieve grounded wardrobe facts."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from itertools import product
from pathlib import Path
from typing import Any

from styleforge.core.candidate_service import FeasibilityState, build_candidate_pool
from styleforge.core.categories import infer_slot
from styleforge.core.garment_attributes import item_matches_subtype
from styleforge.core.relaxation import build_relaxation_plan
from styleforge.core.request_spec import ChangeAction, RequestSpec, interpret_request
from styleforge.agentic.context.prompt_security import scan_prompt_injection
from styleforge.knowledge.retriever import KnowledgeRetriever
from styleforge.models.agent_tasks import Agent1TaskOutput
from styleforge.models.context import ContextPack
from styleforge.models.task import TaskExecutionInput
from styleforge.orchestration.task_router import TaskRoute, TaskType
from styleforge.orchestration.semantic_constraints import item_satisfies_constraints
from styleforge.repositories.database import database_session
from styleforge.repositories.wardrobe_repository import list_items
from styleforge.services.wardrobe_scope import diverse_items, inventory_scope
from styleforge.tools.extension_items import (
    candidate_to_catalog_item,
    extract_color,
    extract_item_concept,
    group_compatible_items,
    infer_candidate_item,
    item_summary,
    matching_subtypes,
    pair_compatibility,
    resolve_anchor_items,
)

# How many candidate UUIDs resolve to named item cards in Agent 1 facts. Agent 2
# sees bare UUIDs everywhere else, so the named prefix lets it match a concrete
# request word ("帽子"/戒指/项链) instead of guessing blind.
_CANDIDATE_TEXT_LIMIT = 120


def _safe_candidate_input(candidate):
    """Remove instruction-like text from transient product metadata.

    The workflow records the original security categories before analysis. The
    fact layer keeps legitimate product fields but never forwards or echoes a
    detected instruction payload as a product name/description.
    """
    if candidate is None:
        return None
    updates: dict[str, str] = {}
    for field in ("name", "subtype", "color", "description", "gender"):
        value = str(getattr(candidate, field, "") or "")
        report = scan_prompt_injection(value, source=f"candidate_item:{field}")
        if report.signal_count:
            updates[field] = ""
    return candidate.model_copy(update=updates) if updates else candidate


def _candidate_item_texts(
    wardrobe, item_ids: list[str], limit: int | None = None
) -> list[dict[str, str]]:
    """Resolve candidate UUIDs to visible item cards (name + type) for Agent 2.

    The cards carry exactly what bare UUIDs hide: the item type and name the
    composer needs to pick a hat when the user says "帽子" or a necklace when
    the user says "项链". Order follows ``item_ids`` (already prioritised by the
    caller), capped by ``limit`` to bound prompt tokens.
    """
    by_id = {item.item_id: item for item in wardrobe}
    cards: list[dict[str, str]] = []
    for uid in item_ids:
        item = by_id.get(uid)
        if item is None:
            continue
        cards.append(
            {"item_id": uid, "name": item.name or "", "item_type": item.item_type}
        )
        if limit is not None and len(cards) >= limit:
            break
    return cards


SLOT_ALIASES = {
    "鞋": "footwear",
    "鞋履": "footwear",
    "footwear": "footwear",
    "shoes": "footwear",
    "外套": "outerwear",
    "outerwear": "outerwear",
    "coat": "outerwear",
    "上衣": "top",
    "top": "top",
    "下装": "bottom",
    "裤子": "bottom",
    "裙子": "bottom",
    "bottom": "bottom",
    "包": "bag",
    "bag": "bag",
    "配饰": "accessory",
    "accessory": "accessory",
}

OUTFIT_TEMPLATES = {
    "top": (("bottom", "footwear"),),
    "bottom": (("top", "footwear"),),
    "one_piece": (("footwear",),),
    "footwear": (("top", "bottom"), ("one_piece",)),
    "outerwear": (("top", "bottom", "footwear"), ("one_piece", "footwear")),
    "bag": (("top", "bottom", "footwear"), ("one_piece", "footwear")),
    "accessory": (("top", "bottom", "footwear"), ("one_piece", "footwear")),
    # 运动/内衣/家居/泳装等特殊槽位按身体部位归类：上半身类视同上装，
    # 下半身类视同下装，其余按完整搭配处理，保证 anchor 槽位永远有模板可套。
    "base_layer_top": (("bottom", "footwear"),),
    "activewear_bra": (("bottom", "footwear"),),
    "sleepwear": (("bottom", "footwear"),),
    "underwear": (("bottom", "footwear"),),
    "swimwear": (("bottom", "footwear"),),
    "swim_coverup": (("bottom", "footwear"),),
    "skiwear": (("top", "bottom", "footwear"), ("one_piece", "footwear")),
    "bathwear": (("top", "bottom", "footwear"), ("one_piece", "footwear")),
    "base_layer_bottom": (("top", "footwear"),),
    "swim_bottom": (("top", "footwear"),),
    "other": (("top", "bottom", "footwear"), ("one_piece", "footwear")),
}


def _available_item_outfit_count(
    anchor_id: str,
    templates: tuple[tuple[str, ...], ...],
    compatible: dict[str, list[dict[str, Any]]],
    *,
    cap: int = 6,
) -> int:
    """Count distinct grounded item sets without materializing a large product."""
    signatures: set[tuple[str, ...]] = set()
    core_slots = {slot for template in templates for slot in template}
    optional_slots = [
        slot for slot in ("outerwear", "bag", "accessory")
        if slot not in core_slots and compatible.get(slot)
    ]
    for template in templates:
        core_groups = [compatible.get(slot) or [] for slot in template]
        if any(not group for group in core_groups):
            continue
        optional_groups = [[None, *compatible[slot]] for slot in optional_slots]
        for core_cards in product(*core_groups):
            additions = product(*optional_groups) if optional_groups else [()]
            for optional_cards in additions:
                ids = [anchor_id, *(str(card["item_id"]) for card in core_cards)]
                ids.extend(str(card["item_id"]) for card in optional_cards if card is not None)
                signatures.add(tuple(sorted(ids)))
                if len(signatures) >= cap:
                    return cap
    return len(signatures)

_REQUESTED_SUPPORT_SLOT_TERMS = {
    "top": ("上衣", "衬衫", "毛衣", "针织衫"),
    "bottom": ("下装", "裤子", "半身裙"),
    # Generic 裙子 in a support request normally asks for a dress; 半身裙 is
    # deliberately kept in bottom above so the two intents remain distinct.
    "one_piece": ("连衣裙", "裙装", "裙子", "dress"),
    "footwear": ("鞋", "靴"),
    "outerwear": ("外套", "外搭", "外层", "开衫", "风衣", "大衣", "夹克"),
    "bag": ("包", "手拿包", "托特包"),
    "accessory": ("配饰", "首饰", "耳环", "耳饰", "项链", "手链", "戒指", "帽子"),
}


def _requested_support_slots(request: str, anchor_slot: str) -> list[str]:
    """Extract only support slots the user explicitly names.

    Anchor words are deliberately narrower than the general router vocabulary:
    a request containing ``连衣裙`` must not accidentally request a bottom slot.
    The returned order follows the stable slot map so prompts and reports stay
    reproducible.
    """
    text = request.strip().lower()
    return [
        slot
        for slot, terms in _REQUESTED_SUPPORT_SLOT_TERMS.items()
        if slot != anchor_slot and any(term in text for term in terms)
    ]


def _knowledge_match_score(item, entry: dict[str, Any]) -> tuple[float, list[str]]:
    score = 0.0
    reasons: list[str] = []
    if item.item_type in set(entry.get("preferred_item_types", [])):
        score += 35.0
        reasons.append("品类符合目标知识")
    if set(entry.get("preferred_subtypes", [])) & set(matching_subtypes(item)):
        score += 40.0
        reasons.append("细分类符合目标知识")
    colors = [str(value).lower() for value in entry.get("preferred_colors", [])]
    if item.color and any(value in item.color.lower() for value in colors):
        score += 25.0
        reasons.append("色彩符合目标知识")
    return score, reasons


def _bounded_balanced_candidates(
    wardrobe,
    current_ids: list[str],
    priority_ids: list[str],
    *,
    limit: int = _CANDIDATE_TEXT_LIMIT,
    priority_budget: int = 40,
) -> list[str]:
    """Bound the flexible-rebuild pool while keeping every core slot covered.

    The full wardrobe can be thousands of items; dumping every UUID into the
    Agent 2 prompt blows the context window (two copies of the same bare list
    alone were ~166k chars, far over the DeepSeek 64k limit). ``priority_ids``
    (required-slot + direction-matched items) come first, then the rest of the
    wardrobe is filled slot-balanced up to ``limit`` so the composer can rebuild
    a complete outfit without starving any slot. Current-outfit items are
    excluded here; Agent 2 sees them separately as ``current_item_ids``.
    """
    seen: set[str] = set(current_ids)
    chosen: list[str] = []
    for uid in priority_ids:
        uid = str(uid)
        if uid in seen:
            continue
        chosen.append(uid)
        seen.add(uid)
        if len(chosen) >= priority_budget:
            break
    if len(chosen) >= limit:
        return chosen[:limit]
    # Bucket the remaining wardrobe by slot, preserving wardrobe order.
    by_slot: dict[str, list[str]] = {}
    for item in wardrobe:
        uid = item.item_id
        if uid in seen:
            continue
        by_slot.setdefault(infer_slot(item.item_type), []).append(uid)
    # Round-robin across slots so no slot is starved within the budget.
    slots = list(by_slot)
    while len(chosen) < limit and slots:
        for slot in list(slots):
            bucket = by_slot[slot]
            if not bucket:
                slots.remove(slot)
                continue
            chosen.append(bucket.pop(0))
            if len(chosen) >= limit:
                break
    return chosen[:limit]


def _knowledge_matches(wardrobe, entries: list[dict[str, Any]], limit: int = 12):
    ranked: list[tuple[float, str, dict[str, Any]]] = []
    for item in wardrobe:
        best_score = 0.0
        best_reasons: list[str] = []
        for entry in entries:
            score, reasons = _knowledge_match_score(item, entry)
            if score > best_score:
                best_score = score
                best_reasons = reasons
        if best_score > 0:
            ranked.append(
                (
                    best_score,
                    item.item_id,
                    {
                        **item_summary(item),
                        "knowledge_match_score": best_score,
                        "match_reasons": best_reasons,
                    },
                )
            )
    ranked.sort(key=lambda value: (-value[0], value[1]))
    return [payload for _, _, payload in ranked[:limit]]


def _resolve_current_outfit(
    database_path: str,
    task_input: TaskExecutionInput,
) -> tuple[str, list[str]]:
    if task_input.current_item_ids:
        return task_input.current_outfit_id, list(task_input.current_item_ids)
    with database_session(database_path) as connection:
        parameters: tuple[object, ...]
        outfit_filter = ""
        if task_input.current_outfit_id:
            outfit_filter = "AND co.outfit_id = %s"
            parameters = (task_input.user_id, task_input.current_outfit_id)
        else:
            parameters = (task_input.user_id,)
        row = connection.execute(
            f"""
            SELECT co.outfit_id, co.item_ids_json
            FROM candidate_outfits AS co
            JOIN styling_runs AS sr ON sr.run_id = co.run_id
            WHERE sr.user_id = %s AND sr.status = 'completed' {outfit_filter}
            ORDER BY sr.created_at DESC, co.rank ASC
            LIMIT 1
            """,  # noqa: S608
            parameters,
        ).fetchone()
    if row is None:
        return "", []
    return row["outfit_id"], list(json.loads(row["item_ids_json"]))


def _flexible_adjustment(
    outfit_id: str,
    wardrobe,
    current_ids: list[str],
    request: str,
    route: TaskRoute,
    retriever: KnowledgeRetriever | None,
    *,
    required_slot: str,
) -> Agent1TaskOutput:
    """Build the Agent 1 contract for a free-form rebuild of the current outfit.

    Nothing is locked and the replaced set is the LLM's own choice: the composer
    may keep or drop any current item and re-pick freely from the candidate
    pool. When ``required_slot`` is set (a slot the current outfit lacks, e.g.
    "加条项链" with no accessory), candidates for that slot are listed first so
    the rebuilt outfit is expected to gain it; ``required_slot_item_ids`` makes
    the guarantee checkable by the hard validator without a slot map.

    Candidate ordering: required-slot items, then direction-matched wardrobe
    items (the knowledge base explains what "更正式一点" etc. means), then the
    rest of the wardrobe as fallback so the composer is never starved.
    """
    required_ids: list[str] = []
    if required_slot:
        required_ids = [
            item.item_id
            for item in wardrobe
            if infer_slot(item.item_type) == required_slot and item.item_id not in current_ids
        ]
    direction_ids: list[str] = []
    if retriever is not None:
        entries = retriever.search(request, kind="style", limit=6)[1]
        if entries:
            direction_ids = [str(item["item_id"]) for item in _knowledge_matches(wardrobe, entries)]
    # Bound the pool: a full wardrobe of UUIDs blows the Agent 2 prompt context
    # (two serialised copies alone were ~166k chars), so priority items come
    # first and the remainder is a slot-balanced sample capped at the limit.
    replacement_ids = _bounded_balanced_candidates(
        wardrobe, current_ids, required_ids + direction_ids
    )
    if not replacement_ids:
        replacement_ids = [item.item_id for item in wardrobe]
    # Named cards let Agent 2 see what each candidate actually is (hat vs ring),
    # so it can match a concrete request word rather than guess from UUIDs.
    # Cover the whole bounded pool — when direction retrieval misses, the pool
    # is the slot-balanced fallback, and the composer still needs names.
    candidate_texts = _candidate_item_texts(
        wardrobe, replacement_ids, limit=_CANDIDATE_TEXT_LIMIT
    )
    by_id = {item.item_id: item for item in wardrobe}
    # Type map over the same pool + current outfit (bounded token cost); the
    # validator uses it to reject duplicate core slots such as two pairs of
    # shoes. Candidates without a card carry no type and are skipped there.
    typed_ids = list(replacement_ids) + list(current_ids)
    candidate_item_types = {
        uid: by_id[uid].item_type for uid in typed_ids if uid in by_id
    }
    facts: dict[str, Any] = {
        "current_outfit_id": outfit_id,
        "current_item_ids": current_ids,
        "locked_item_ids": [],
        "replaced_item_ids": [],
        "replacement_item_ids": replacement_ids,
        "adjustment_mode": "flexible",
        "candidate_item_texts": candidate_texts,
        "current_item_texts": _candidate_item_texts(wardrobe, current_ids),
        "candidate_item_types": candidate_item_types,
    }
    if required_slot:
        facts["required_slot"] = required_slot
        facts["required_slot_item_ids"] = [str(item_id) for item_id in required_ids]
        intent_summary = f"当前搭配缺少 {required_slot}，自主重建整套以补充该槽位"
    else:
        intent_summary = "整体调整当前搭配（正式度/颜色/风格方向）"
    return Agent1TaskOutput(
        task_type=route.task_type,
        intent_summary=intent_summary,
        resolved_target={"target_slot": "", "current_outfit_id": outfit_id},
        constraints={
            "locked_item_ids": [],
            "replaced_item_ids": [],
            "adjustment_mode": "flexible",
        },
        facts=facts,
        candidate_item_ids=replacement_ids,
    )


def _describe_changes(spec: RequestSpec) -> str:
    """One-line intent summary derived from the parsed change set."""
    verb = {
        ChangeAction.ADD: "补充",
        ChangeAction.REMOVE: "移除",
        ChangeAction.REPLACE: "替换为",
        ChangeAction.ADD_OR_REPLACE: "补充或替换为",
        ChangeAction.KEEP: "保持",
    }
    parts: list[str] = []
    for change in spec.changes:
        target = change.target
        label = (
            change.source_text
            or target.item_type
            or target.subtype
            or target.slot
            or "该单品"
        )
        parts.append(f"{verb.get(change.action, change.action.value)}{label}")
    for lock in spec.locks:
        parts.append(f"锁定{lock.source_text}")
    return "；".join(parts)


def _structured_modify(
    outfit_id: str,
    current_ids: list[str],
    wardrobe,
    pool,
    spec: RequestSpec,
    route: TaskRoute,
) -> Agent1TaskOutput:
    """Agent 1 contract for a change-set-driven modify.

    The user expressed explicit changes (add/remove/replace/lock); CandidateService
    turned those into facts: which current items stay locked/kept, which are
    replaced, and a constraint-aware candidate pool (REMOVE targets excluded
    pool-wide, positive changes retrieved by their own target).  ``target_slot``
    no longer decides what is searched or locked -- the change set does.
    """
    locked_ids = pool.lock_ids + pool.keep_ids
    replacement_ids = pool.candidate_item_ids
    by_id = {item.item_id: item for item in wardrobe}
    candidate_texts = _candidate_item_texts(
        wardrobe, replacement_ids, limit=_CANDIDATE_TEXT_LIMIT
    )
    typed_ids = list(replacement_ids) + list(current_ids)
    candidate_item_types = {
        uid: by_id[uid].item_type for uid in typed_ids if uid in by_id
    }
    relaxation = build_relaxation_plan(pool, spec, wardrobe)
    feasibility_report = {
        "state": pool.feasibility.value,
        "unmet_constraints": pool.unmet_constraints,
        "excluded_item_types": pool.excluded_type_subtypes,
        "excluded_colors": pool.excluded_colors,
        "per_change_candidates": pool.add_change_candidates,
        "coverage": [
            {
                "change_id": cov.change_id,
                "action": cov.action.value,
                "strength": cov.strength.value,
                "source_text": cov.source_text,
                "target": cov.target.model_dump(),
                "exact_ids": cov.exact_ids,
                "relaxed_ids": cov.relaxed_ids,
                "all_target_ids": cov.all_target_ids,
                "prefer_missed_ids": cov.prefer_missed_ids,
                "unmet_prefer_colors": cov.unmet_prefer_colors,
            }
            for cov in pool.coverage
        ],
        # Generic relaxation policy for every MUST positive change: which levels
        # (exact -> drop PREFER -> drop MUST colour -> broaden type) unlock
        # which candidates, and which change is cheapest to satisfy. Facts for
        # Agent 2's decision; nothing is relaxed here.
        "relaxation_plan": relaxation.model_dump(mode="json"),
    }
    # Concern B: an anaphor CandidateService anchored to a concrete current item
    # ("把这件大衣换成西装" hitting the session's coat) is no longer an open
    # question from the caller's perspective.  Dump the *effective* spec --
    # without the resolved anaphor -- so Agent 2 does not see a stale
    # clarification obligation next to a resolved subject.
    effective_spec = spec
    if (
        pool.feasibility is not FeasibilityState.NEEDS_CLARIFICATION
        and "anaphoric_reference" in spec.unresolved_fields
    ):
        effective_spec = spec.model_copy(
            update={
                "unresolved_fields": [
                    field
                    for field in spec.unresolved_fields
                    if field != "anaphoric_reference"
                ]
            }
        )
    return Agent1TaskOutput(
        task_type=route.task_type,
        intent_summary=_describe_changes(spec),
        resolved_target={"target_slot": "", "current_outfit_id": outfit_id},
        constraints={
            "locked_item_ids": locked_ids,
            "replaced_item_ids": pool.replace_ids,
            "feasibility": pool.feasibility.value,
        },
        facts={
            "current_outfit_id": outfit_id,
            "current_item_ids": current_ids,
            "locked_item_ids": locked_ids,
            "replaced_item_ids": pool.replace_ids,
            "replacement_item_ids": replacement_ids,
            "adjustment_mode": "structured",
            # The parsed intent plus its feasibility facts so Agent 2 can see
            # exactly what was asked and what the pool can offer.
            "request_spec": effective_spec.model_dump(mode="json"),
            "feasibility_report": feasibility_report,
            "candidate_item_texts": candidate_texts,
            "current_item_texts": _candidate_item_texts(wardrobe, current_ids),
            "candidate_item_types": candidate_item_types,
        },
        candidate_item_ids=replacement_ids,
        needs_clarification=pool.feasibility is FeasibilityState.NEEDS_CLARIFICATION,
        clarification_question=(
            "你提到要替换的那件单品缺少具体指向，请补充品类，或从衣橱中指定一件。"
        ),
    )


def _analyze_modify(
    database_path: str,
    task_input: TaskExecutionInput,
    route: TaskRoute,
    wardrobe,
    retriever: KnowledgeRetriever | None = None,
) -> Agent1TaskOutput:
    outfit_id, current_ids = _resolve_current_outfit(database_path, task_input)
    if not current_ids:
        return Agent1TaskOutput(
            task_type=route.task_type,
            intent_summary="在保持其他单品不变的前提下修改当前搭配",
            resolved_target={"target_slot": ""},
            constraints={"locked_non_target_items": True},
            facts={"current_outfit_id": outfit_id, "current_item_ids": current_ids},
            needs_clarification=True,
            clarification_question="请补充当前搭配。",
        )
    wardrobe_by_id = {item.item_id: item for item in wardrobe}
    missing_ids = sorted(set(current_ids) - set(wardrobe_by_id))
    if missing_ids:
        raise ValueError(f"Current outfit contains items outside the active wardrobe: {missing_ids[:3]}")

    spec = interpret_request(task_input.request)
    if spec.changes:
        # Explicit change set: retrieval is constraint-aware, and the router's
        # target_slot no longer decides what is searched or locked.
        pool = build_candidate_pool(spec, wardrobe, current_ids)
        return _structured_modify(outfit_id, current_ids, wardrobe, pool, spec, route)

    # No explicit change (e.g. "更正式一点"): the LLM understands the requested
    # direction and freely rebuilds the whole outfit. Nothing is locked; the
    # pool is direction-matched items with wardrobe fallback.
    raw_slot = task_input.target_slot.strip().lower() or str(route.extracted.get("target_slot", ""))
    target_slot = SLOT_ALIASES.get(raw_slot, raw_slot)
    if target_slot:
        # Rare legacy path: a slot was routed/extracted without a parsed change
        # (e.g. a slot the current outfit lacks). Rebuild so it gains that slot.
        return _flexible_adjustment(
            outfit_id, wardrobe, current_ids, task_input.request, route, retriever,
            required_slot=target_slot,
        )
    return _flexible_adjustment(
        outfit_id, wardrobe, current_ids, task_input.request, route, retriever,
        required_slot="",
    )


def _is_multi_use_item_request(request: str) -> bool:
    normalized = unicodedata.normalize("NFKC", request).casefold()
    return any(marker in normalized for marker in (
        "多用几次", "多穿几次", "提高利用率", "提升利用率", "不同用途", "多种用途",
        "不同场景", "一衣多穿", "多场景", "more use", "different use cases",
    ))


def _verified_support_ids(items, goals) -> dict[str, set[str]]:
    """Require the same product to satisfy every hard goal for its slot."""
    from styleforge.orchestration.semantic_constraints import (
        SemanticFitGoal,
        product_verification_issues,
    )
    from styleforge.services.requirement_evidence import build_candidate_evidence_matrix

    verified: dict[str, set[str]] = {}
    for raw in goals:
        goal = raw if isinstance(raw, SemanticFitGoal) else SemanticFitGoal.model_validate(raw)
        if (
            goal.priority != "required"
            or goal.evidence_basis != "product_verification"
            or goal.slot == "outfit"
        ):
            continue
        # A matrix for each goal avoids merging goals with the same source text
        # before intersecting their candidate IDs. Citations are capped, IDs are not.
        row = build_candidate_evidence_matrix(
            candidate_index=1, items=items, fit_goals=[goal], requirements=[goal.source_text],
        ).rows[0]
        cited = set(row.item_ids)
        eligible = {
            str(item.item_id) for item in items
            if str(item.item_id) in cited and not product_verification_issues([item], [goal])
        }
        if goal.slot in verified:
            verified[goal.slot].intersection_update(eligible)
        else:
            verified[goal.slot] = eligible
    return verified


def _restore_functional_support(anchor, wardrobe, slots, compatible, goals):
    """Recover one missing catalog-backed alternative per functional goal."""
    from styleforge.orchestration.semantic_constraints import SemanticFitGoal

    for raw in goals:
        goal = raw if isinstance(raw, SemanticFitGoal) else SemanticFitGoal.model_validate(raw)
        if (
            goal.slot not in slots
            or goal.slot == infer_slot(anchor.item_type)
            or goal.slot == "outfit"
            or (goal.capability == "other" and not goal.verification_terms)
            or (goal.priority == "required" and goal.evidence_basis == "product_verification")
        ):
            continue
        # Use the strict catalog matcher solely for recall. The routed goal
        # and the Critic's decision policy must not change.
        probe = goal.model_copy(update={
            "priority": "required", "evidence_basis": "product_verification",
        })
        pool = [item for item in wardrobe if infer_slot(item.item_type) == goal.slot]
        supported = _verified_support_ids(pool, [probe]).get(goal.slot, set())
        current = compatible.get(goal.slot) or []
        if not supported or any(str(card["item_id"]) in supported for card in current):
            continue
        score, item = min(
            ((pair_compatibility(anchor, item), item) for item in pool if str(item.item_id) in supported),
            key=lambda row: (-row[0], str(row[1].item_id)),
        )
        # Keep the supplement visible to bounded revision prompts without
        # displacing any existing candidate or changing semantic scores.
        compatible[goal.slot] = [{**item_summary(item), "pair_score": score}, *current]


def _analyze_style_or_item(
    task_input: TaskExecutionInput,
    route: TaskRoute,
    wardrobe,
    retriever: KnowledgeRetriever,
    context_pack: ContextPack | None = None,
    wardrobe_retriever: Any | None = None,
    connection: Any | None = None,
) -> Agent1TaskOutput:
    kind = "style" if route.task_type is TaskType.STYLE_ADVICE else "item"
    evidence, entries = retriever.search(task_input.request, kind=kind, limit=6)
    matches = _knowledge_matches(wardrobe, entries)
    if route.task_type is TaskType.STYLE_ADVICE:
        normalized_request = task_input.request.casefold()
        reference = None
        if route.extracted.get("style_reference_only"):
            selected_id = task_input.item_id or task_input.selected_item_id
            reference = next((i for i in wardrobe if i.item_id == selected_id), None)
            wardrobe = [i for i in wardrobe if i.item_id != selected_id]
        style_context_markers = (
            "通勤", "上班", "约会", "婚礼", "晚宴", "活动", "旅行", "聚会", "面试",
            "久走", "步行", "走动", "不穿", "不要穿", "鞋", "场合",
        )
        analysis_only_markers = ("先帮我分析", "哪些元素", "风格特点", "是什么风格")
        false_premise_markers = ("直接当我有", "假设我有", "别说缺东西")
        needs_style_context = bool(
            not (route.extracted.get("scenarios") or [])
            and not any(marker in normalized_request for marker in style_context_markers)
            and not any(marker in normalized_request for marker in analysis_only_markers)
            and not any(marker in normalized_request for marker in false_premise_markers)
            and any(marker in normalized_request for marker in (
                "搭一套", "给我搭", "帮我搭", "搭得", "结合我的衣服", "用我的衣橱", "用衣橱搭",
            ))
        )
        style_clarification = (
            "这套风格主要用于什么场合、是否需要久走？本次有没有不想穿的鞋型或单品？"
            if needs_style_context else ""
        )
        target = str(entries[0]["title"]) if entries else task_input.request.strip()
        if reference is not None:
            target = f"仅参考{reference.name}的风格，用其他单品搭配"
        # A style guide is supporting knowledge, not permission to invent
        # products. Keep a bounded, slot-balanced set of real wardrobe cards in
        # the Agent contract even when no knowledge keyword matches an item.
        semantic_constraints = list(route.extracted.get("item_constraints") or [])
        eligible_wardrobe = [
            item for item in wardrobe
            if item_satisfies_constraints(item, semantic_constraints)
        ]
        eligible_ids = {item.item_id for item in eligible_wardrobe}
        matches = [
            item for item in matches if str(item.get("item_id") or "") in eligible_ids
        ]
        matched_ids = [str(item["item_id"]) for item in matches]
        by_id = {item.item_id: item for item in eligible_wardrobe}
        ordered = [by_id[uid] for uid in matched_ids if uid in by_id]
        ordered.extend(item for item in eligible_wardrobe if item.item_id not in matched_ids)
        retrieval = {"semantic_available": False, "errors": []}
        if wardrobe_retriever is not None:
            try:
                outcome = wardrobe_retriever.search(
                    str(route.extracted.get("retrieval_query") or task_input.request),
                    eligible_wardrobe, connection=connection, limit=32,
                )
                scores = outcome.final_scores
                if scores:
                    groups: dict[str, list[Any]] = {}
                    for item in sorted(eligible_wardrobe, key=lambda item: -scores.get(item.item_id, -1.0)):
                        groups.setdefault(infer_slot(item.item_type), []).append(item)
                    # Retain diversity only among the most relevant candidates
                    # per category; arbitrary full-wardrobe family heads lose.
                    ordered = [item for group in groups.values() for item in group[:10]]
                retrieval = {"semantic_available": outcome.semantic_available,
                             "mode": outcome.mode, "errors": list(outcome.diagnostics.get("errors") or [])}
            except Exception as error:
                retrieval["errors"] = [type(error).__name__]
        candidate_ids = [item.item_id for item in diverse_items(ordered, 32)]
        grounded_cards = [
            item_summary(by_id[item_id])
            for item_id in candidate_ids
            if item_id in by_id
        ]
        # Reranking can remove earlier knowledge matches from the final scope.
        # Every visible wardrobe card must belong to the same candidate allow-list.
        selected_matches = {
            str(item["item_id"]): item for item in matches
            if str(item["item_id"]) in candidate_ids
        }
        authoritative_matches = [
            {**card, **{
                key: selected_matches[card["item_id"]][key]
                for key in ("knowledge_match_score", "match_reasons")
                if key in selected_matches[card["item_id"]]
            }}
            for card in grounded_cards if card["item_id"] in selected_matches
        ] or grounded_cards[:12]
        slots = {infer_slot(by_id[uid].item_type) for uid in candidate_ids}
        return Agent1TaskOutput(
            task_type=route.task_type,
            intent_summary=f"理解目标风格 {target}，检索知识依据和衣橱可落地单品",
            resolved_target={"style": target, "knowledge_entry_ids": [e["id"] for e in entries]},
            constraints={"wardrobe_only": True, "knowledge_is_supporting_evidence": True},
            facts={
                "user_request": task_input.request,
                "knowledge_entries": entries,
                "wardrobe_matches": authoritative_matches,
                "style_wardrobe_items": grounded_cards,
                **({"style_reference_only": item_summary(reference)} if reference is not None else {}),
                "style_outfit_structurally_possible": "footwear" in slots and (
                    "one_piece" in slots or {"top", "bottom"} <= slots),
                "style_retrieval": retrieval,
                "semantic_item_constraints": semantic_constraints,
                "semantic_required_slots": list(route.extracted.get("required_slots") or []),
                "semantic_fit_goals": list(route.extracted.get("fit_goals") or []),
                "inventory_scope": inventory_scope(wardrobe, candidate_ids),
            },
            evidence=evidence,
            candidate_item_ids=candidate_ids,
            needs_clarification=bool(style_clarification),
            clarification_question=style_clarification,
        )

    selected_id = str(
        route.extracted.get("confirmed_anchor_id")
        or task_input.item_id
        or task_input.selected_item_id
        or ""
    )
    if not selected_id:
        selected_id = ""
    anchors = resolve_anchor_items(wardrobe, task_input.request, item_id=selected_id)
    anchor = anchors[0] if len(anchors) == 1 else None
    anchor_source = "wardrobe"
    clarification = ""
    if len(anchors) > 1:
        clarification = "衣橱中找到多件符合描述的单品，请选择具体一件。"
    if not anchors and selected_id:
        clarification = "当前衣橱里找不到你选的单品，请重新选择。"
        anchor_source = "unresolved"
    elif anchor is None and not anchors:
        candidate = _safe_candidate_input(
            task_input.candidate_item or infer_candidate_item(task_input.request)
        )
        if candidate is not None:
            anchor = candidate_to_catalog_item(candidate)
            anchor_source = "candidate"
        else:
            clarification = "请说明具体单品的品类、颜色，或从衣橱中选择一件单品。"
            anchor_source = "unresolved"
    compatible: dict[str, list[dict[str, Any]]] = {}
    requested_support_slots: list[str] = []
    semantic_issues: list[str] = []
    support_retrieval: dict[str, Any] = {}
    if anchor is not None:
        anchor_slot = infer_slot(anchor.item_type)
        templates = OUTFIT_TEMPLATES.get(anchor_slot, ())
        slots = {slot for template in templates for slot in template}
        requested_support_slots = _requested_support_slots(
            task_input.request, anchor_slot
        )
        if route.reason.startswith("llm_semantic_route:") or route.extracted.get("task_spec"):
            requested_support_slots = [slot for slot in route.extracted.get("required_slots") or []
                                       if slot != anchor_slot]
        choice_slots = list(dict.fromkeys(slot for choice in route.extracted.get("slot_choices") or []
                                          for slot in choice["slots"] if slot != anchor_slot))
        slots.update(requested_support_slots)
        slots.update(choice_slots)
        requested_scenarios = list(route.extracted.get("scenarios") or [])
        if task_input.max_results > 1 or len(requested_scenarios) > 1:
            # Multi-look requests need real variation beyond changing one core
            # item. These remain optional candidates, never hard requirements.
            slots.update({"outerwear", "bag", "accessory"})
        from styleforge.orchestration.semantic_constraints import semantic_constraint_issues

        eligible_wardrobe = [item for item in wardrobe
                            if item_satisfies_constraints(item, route.extracted.get("item_constraints"))]
        semantic_issues = semantic_constraint_issues(
            [anchor, *eligible_wardrobe], route.extracted.get("item_constraints"), inventory=True,
            slot_choices=route.extracted.get("slot_choices"), required_slots=route.extracted.get("required_slots"),
        )
        if not item_satisfies_constraints(anchor, route.extracted.get("item_constraints")):
            semantic_issues.append("指定锚点单品与用户明确的单品或功能约束冲突")
            if selected_id:
                route.extracted['pending_field'] = 'anchor_description_conflict'
                clarification = (
                    f"你选的是「{anchor.name}」，衣橱记录无法确认它符合你的描述。"
                    "要保留这件单品，还是按描述重新选一件？"
                )
        # Apply product evidence before approximate retrieval, score thresholds
        # and fallback. An OR branch must stay conditional until a slot is chosen.
        fit_goals = list(route.extracted.get("fit_goals") or [])
        verified = _verified_support_ids(
            [anchor, *(item for item in eligible_wardrobe if item.item_id != anchor.item_id)],
            fit_goals,
        )
        if anchor_slot in verified and str(anchor.item_id) not in verified[anchor_slot]:
            semantic_issues.append("指定锚点单品缺少用户要求的功能证据")
        for slot in verified:
            if slot != anchor_slot and slot not in choice_slots and slot not in requested_support_slots:
                requested_support_slots.append(slot)
                slots.add(slot)
        if verified:
            eligible_wardrobe = [
                item for item in eligible_wardrobe
                if (slot := infer_slot(item.item_type)) not in verified
                or str(item.item_id) in verified[slot]
            ]
        compatible, support_retrieval = _rank_compatibility_support(
            anchor, [item for item in eligible_wardrobe if item.item_id != anchor.item_id],
            slots, core_slots={slot for template in templates for slot in template},
            core_templates=templates, wardrobe_retriever=wardrobe_retriever,
            connection=connection,
            context_query=str(route.extracted.get("retrieval_query") or task_input.request),
            fit_goals=fit_goals,
        )
        # An explicitly requested support slot is a hard output requirement.
        # If the normal compatibility threshold removes every item, retain the
        # best real wardrobe options with their lower score rather than silently
        # omitting the slot or inventing an item.
        for requested_slot in dict.fromkeys([*requested_support_slots, *choice_slots]):
            if compatible.get(requested_slot):
                continue
            ranked = sorted(
                (
                    (pair_compatibility(anchor, item), item)
                    for item in eligible_wardrobe
                    if item.item_id != anchor.item_id
                    and infer_slot(item.item_type) == requested_slot
                ),
                key=lambda value: (-value[0], value[1].item_id),
            )
            if ranked:
                compatible[requested_slot] = [
                    {
                        **item_summary(item),
                        "pair_score": score,
                        "compatibility_warning": "用户明确要求该槽位，已保留低于常规阈值的最佳真实候选",
                    }
                    for score, item in ranked[:3]
                ]
        _restore_functional_support(anchor, eligible_wardrobe, slots, compatible, fit_goals)
        semantic_issues.extend(
            f"用户明确要求的 {slot} 在当前衣柜没有符合约束的候选"
            for slot in requested_support_slots if not compatible.get(slot)
        )
        from styleforge.orchestration.semantic_constraints import slot_choice_issues

        semantic_issues.extend(slot_choice_issues(
            {anchor_slot, *(slot for slot, cards in compatible.items() if cards)},
            route.extracted.get("slot_choices"),
        ))
        support_ids = {str(card["item_id"]) for group in compatible.values() for card in group}
        support_ids.add(str(anchor.item_id))
        matches = [card for card in matches if str(card["item_id"]) in support_ids]
    requested_scenarios = list(route.extracted.get("scenarios") or [])
    if (
        anchor is not None
        and _is_multi_use_item_request(task_input.request)
        and not requested_scenarios
        and not clarification
    ):
        clarification = (
            "你希望这件单品重点覆盖哪些不同用途？例如室内活动、户外运动或活动后休闲，"
            "请列出最想覆盖的三种场景。"
        )
    available_outfit_count = (
        _available_item_outfit_count(str(anchor.item_id), templates, compatible)
        if anchor is not None else 0
    )
    facts = {
        "user_request": task_input.request,
        "output_target_count": min(3, task_input.max_results),
        "knowledge_entries": entries,
        "wardrobe_matches": matches,
        "anchor_item": item_summary(anchor) if anchor is not None else None,
        "anchor_source": anchor_source,
        "anchor_candidates": [item_summary(item) for item in anchors],
        "compatible_items_by_slot": compatible,
        "support_retrieval": support_retrieval,
        "requested_support_slots": requested_support_slots,
        "requested_scenarios": requested_scenarios,
        "available_distinct_outfit_count": available_outfit_count,
        "semantic_slot_choices": list(route.extracted.get("slot_choices") or []),
        "semantic_item_constraints": list(route.extracted.get("item_constraints") or []),
        "semantic_fit_goals": list(route.extracted.get("fit_goals") or []),
        "semantic_preflight_issues": list(dict.fromkeys(semantic_issues)),
    }
    candidate_ids = [
        str(item["item_id"])
        for slot_items in compatible.values()
        for item in slot_items
    ]
    candidate_ids.extend(str(item["item_id"]) for item in matches)
    if anchor_source == "wardrobe" and anchor is not None:
        candidate_ids.insert(0, anchor.item_id)
    return Agent1TaskOutput(
        task_type=route.task_type,
        intent_summary="定位目标单品，将其作为锚点检索衣橱内可搭配单品",
        resolved_target={
            "item_concept": extract_item_concept(task_input.request) or {},
            "color": extract_color(task_input.request),
            "anchor_source": anchor_source,
        },
        constraints={
            "lock_anchor_item": True,
            "wardrobe_only_for_supporting_items": True,
            "required_support_slots": requested_support_slots,
        },
        facts=facts,
        evidence=evidence,
        candidate_item_ids=list(dict.fromkeys(candidate_ids)),
        needs_clarification=bool(clarification),
        clarification_question=clarification,
    )


_COMPATIBILITY_SLOT_LABELS = {
    "top": "top or blouse",
    "bottom": "pants or skirt",
    "one_piece": "dress or jumpsuit",
    "footwear": "shoes",
    "outerwear": "coat or jacket",
    "bag": "handbag",
    "accessory": "fashion accessory",
}


def _compatibility_query(candidate, slot: str) -> str:
    candidate_text = " ".join(
        value.strip()
        for value in (
            candidate.name,
            candidate.color,
            " ".join(candidate.features),
            candidate.description,
        )
        if value and value.strip()
    )
    slot_label = _COMPATIBILITY_SLOT_LABELS.get(slot, slot)
    return f"{slot_label} in a cohesive outfit paired with {candidate_text}".strip()


def _rank_compatibility_support(
    candidate,
    wardrobe,
    slots: set[str],
    *,
    core_slots: set[str],
    core_templates: tuple[tuple[str, ...], ...],
    wardrobe_retriever: Any | None,
    connection: Any | None,
    context_query: str = "",
    fit_goals: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Rank complementary wardrobe items with FashionCLIP when available."""
    def template_coverage(
        grouped_items: dict[str, list[dict[str, Any]]],
    ) -> tuple[list[str], int, float]:
        templates = [tuple(template) for template in core_templates if template]
        if not templates:
            templates = [tuple(sorted(core_slots))]
        ranked = []
        for template in templates:
            covered = sorted(slot for slot in template if grouped_items.get(slot))
            coverage = len(covered) / len(template) if template else 0.0
            ranked.append((coverage, -len(template), covered, len(template)))
        _coverage, _size_order, covered, size = max(ranked, default=(0.0, 0, [], 0))
        return covered, size, _coverage

    fallback = group_compatible_items(candidate, wardrobe, slots)
    fallback_top_scores = [
        float(items[0].get("pair_score") or 0.0)
        for items in fallback.values()
        if items
    ]
    fallback_covered, fallback_size, fallback_coverage = template_coverage(fallback)
    candidate_fields = (
        candidate.name,
        candidate.color,
        " ".join(candidate.features),
        candidate.description,
    )
    candidate_attribute_coverage = sum(bool(value.strip()) for value in candidate_fields) / len(
        candidate_fields
    )
    base_evidence = {
        "mode": "metadata_fallback",
        "semantic_available": False,
        "semantic_slots": [],
        "metadata_fallback_slots": sorted(fallback),
        "core_slot_count": fallback_size,
        "core_covered_slots": fallback_covered,
        "core_coverage": fallback_coverage,
        "candidate_attribute_coverage": candidate_attribute_coverage,
        "mean_top_semantic_score": 0.0,
        "mean_top_fit_goal_score": 0.0,
        "fit_goal_slots": [],
        "mean_top_pair_score": (
            round(sum(fallback_top_scores) / len(fallback_top_scores), 2)
            if fallback_top_scores
            else 0.0
        ),
        "errors": [],
    }
    if wardrobe_retriever is None:
        return fallback, base_evidence

    slot_order = sorted(slots)
    groups = {
        slot: [item for item in wardrobe if infer_slot(item.item_type) == slot]
        for slot in slot_order
    }
    goal_text_by_slot: dict[str, list[str]] = {slot: [] for slot in slot_order}
    for raw_goal in fit_goals or []:
        goal = raw_goal if isinstance(raw_goal, dict) else raw_goal.model_dump(mode="json")
        target = str(goal.get("slot") or "")
        text = " ".join(str(goal.get(key) or "").strip() for key in ("source_text", "goal")).strip()
        if not text:
            continue
        for slot in slot_order:
            if target in {slot, "outfit"}:
                goal_text_by_slot[slot].append(text)
    query_specs: list[tuple[str, str, str, list[Any]]] = []
    for slot in slot_order:
        compatibility_query = _compatibility_query(candidate, slot)
        query_specs.append((
            "base", slot, f"{context_query[:100]} {compatibility_query}".strip(), groups[slot],
        ))
        goal_text = " ".join(dict.fromkeys(goal_text_by_slot[slot]))
        if goal_text:
            query_specs.append((
                "fit_goal", slot, f"{goal_text[:220]} {compatibility_query}".strip(), groups[slot],
            ))
    queries = [spec[2] for spec in query_specs]
    query_groups = [spec[3] for spec in query_specs]
    try:
        if hasattr(wardrobe_retriever, "search_many"):
            outcomes = wardrobe_retriever.search_many(
                queries,
                query_groups,
                connection=connection,
                limit=8,
            )
        else:
            outcomes = [
                wardrobe_retriever.search(
                    query,
                    group,
                    connection=connection,
                    limit=8,
                )
                for query, group in zip(queries, query_groups, strict=True)
            ]
    except Exception as error:
        return fallback, {**base_evidence, "errors": [type(error).__name__]}

    grouped: dict[str, list[dict[str, Any]]] = {}
    semantic_slots: list[str] = []
    metadata_fallback_slots: list[str] = []
    semantic_top_scores: list[float] = []
    fit_goal_top_scores: list[float] = []
    pair_top_scores: list[float] = []
    errors: list[str] = []
    outcome_by_key = {
        (kind, slot): outcome
        for (kind, slot, _query, _group), outcome in zip(query_specs, outcomes, strict=True)
    }
    for slot in slot_order:
        group = groups[slot]
        outcome = outcome_by_key[("base", slot)]
        fit_outcome = outcome_by_key.get(("fit_goal", slot))
        errors.extend(str(value) for value in outcome.diagnostics.get("errors", []))
        if fit_outcome is not None:
            errors.extend(str(value) for value in fit_outcome.diagnostics.get("errors", []))
        by_id = {str(item.item_id): item for item in group}
        scored: list[dict[str, Any]] = []
        semantic_available = bool(outcome.semantic_available and outcome.final_scores)
        fit_available = bool(
            fit_outcome is not None and fit_outcome.semantic_available and fit_outcome.final_scores
        )
        if semantic_available or fit_available:
            semantic_slots.append(slot)
            item_ids = list(dict.fromkeys([
                *outcome.item_ids,
                *(fit_outcome.item_ids if fit_outcome is not None else []),
            ]))
            for item_id in item_ids:
                item = by_id.get(str(item_id))
                if item is None:
                    continue
                base_value = outcome.final_scores.get(item_id)
                fit_value = fit_outcome.final_scores.get(item_id) if fit_available else None
                if base_value is None and fit_value is None:
                    continue
                semantic_score = 100.0 * float(base_value if base_value is not None else fit_value)
                fit_score = 100.0 * float(fit_value) if fit_value is not None else None
                metadata_score = pair_compatibility(candidate, item)
                pair_score = round(
                    (0.5 * semantic_score + 0.25 * metadata_score + 0.25 * fit_score)
                    if fit_score is not None
                    else (0.7 * semantic_score + 0.3 * metadata_score),
                    2,
                )
                if pair_score < 45.0:
                    continue
                card = {
                    **item_summary(item),
                    "pair_score": pair_score,
                    "semantic_score": round(semantic_score, 2),
                    "metadata_pair_score": round(metadata_score, 2),
                }
                if fit_score is not None:
                    card["fit_goal_score"] = round(fit_score, 2)
                scored.append(card)
        if not scored:
            scored = list(fallback.get(slot, []))
            if scored:
                metadata_fallback_slots.append(slot)
        if scored:
            scored = list({str(card["item_id"]): card for card in scored}.values())
            scored.sort(key=lambda card: (-float(card.get("pair_score") or 0), str(card["item_id"])))
            grouped[slot] = scored[:8]
            pair_top_scores.append(float(scored[0].get("pair_score") or 0.0))
            if "semantic_score" in scored[0]:
                semantic_top_scores.append(float(scored[0]["semantic_score"]))
            if any("fit_goal_score" in card for card in scored):
                fit_goal_top_scores.append(max(float(card.get("fit_goal_score") or 0.0) for card in scored))

    covered, core_slot_count, core_coverage = template_coverage(grouped)
    evidence = {
        "mode": "fashionclip_hybrid" if semantic_slots else "metadata_fallback",
        "semantic_available": bool(semantic_slots),
        "semantic_slots": sorted(semantic_slots),
        "fit_goal_slots": sorted(slot for slot in slot_order if goal_text_by_slot[slot]),
        "metadata_fallback_slots": sorted(metadata_fallback_slots),
        "core_slot_count": core_slot_count,
        "core_covered_slots": covered,
        "core_coverage": core_coverage,
        "candidate_attribute_coverage": candidate_attribute_coverage,
        "mean_top_semantic_score": (
            round(sum(semantic_top_scores) / len(semantic_top_scores), 2)
            if semantic_top_scores
            else 0.0
        ),
        "mean_top_fit_goal_score": (
            round(sum(fit_goal_top_scores) / len(fit_goal_top_scores), 2)
            if fit_goal_top_scores
            else 0.0
        ),
        "mean_top_pair_score": (
            round(sum(pair_top_scores) / len(pair_top_scores), 2)
            if pair_top_scores
            else 0.0
        ),
        "errors": sorted(set(filter(None, errors))),
    }
    return grouped or fallback, evidence


def _normalized_product_name(name: str) -> str:
    """Normalize punctuation/case only; do not guess product identity."""
    tokens = re.findall(r"\w+", unicodedata.normalize("NFKC", name).casefold())
    return " ".join(tokens) if len(tokens) >= 3 and sum(map(len, tokens)) >= 12 else ""


_PURCHASE_DECISION_MARKERS = (
    "值得买", "值不值得", "要不要买", "该不该买", "适合买", "购买", "入手",
    "加入衣橱", "添进衣橱", "buy", "purchase", "worth buying",
)

_USAGE_SCENARIO_MARKERS = (
    "办公室", "办公", "上班", "通勤", "职场", "日常", "周末", "约会", "晚餐",
    "晚宴", "婚礼", "旅行", "出差", "聚会", "派对", "活动", "演出", "音乐会",
    "展览", "校园", "面试", "会议", "典礼", "度假", "居家", "office", "commute",
    "work", "dinner", "wedding", "travel", "party", "concert", "interview",
)


def _is_purchase_decision_request(request: str) -> bool:
    normalized = unicodedata.normalize("NFKC", request).casefold()
    if any(marker in normalized for marker in _PURCHASE_DECISION_MARKERS):
        return True
    return (
        ("值得" in normalized or "适合" in normalized or "应该" in normalized)
        and ("加入" in normalized or "添进" in normalized)
        and ("衣橱" in normalized or "衣柜" in normalized)
    )


def _explicit_usage_scenarios(request: str, extracted: Any) -> list[str]:
    """Keep router-grounded scenarios and add only literal common scenario mentions."""
    scenarios = [str(value).strip() for value in (extracted or []) if str(value).strip()]
    normalized = unicodedata.normalize("NFKC", request).casefold()
    scenarios.extend(marker for marker in _USAGE_SCENARIO_MARKERS if marker in normalized)
    return list(dict.fromkeys(scenarios))[:6]


def _analyze_compatibility(
    task_input: TaskExecutionInput,
    route: TaskRoute,
    wardrobe,
    retriever: KnowledgeRetriever,
    *,
    wardrobe_retriever: Any | None = None,
    connection: Any | None = None,
) -> Agent1TaskOutput:
    candidate_input = _safe_candidate_input(
        task_input.candidate_item or infer_candidate_item(task_input.request)
    )
    if candidate_input is None:
        return Agent1TaskOutput(
            task_type=route.task_type,
            intent_summary="判断候选新品与当前衣橱的兼容性",
            constraints={"candidate_is_transient": True, "wardrobe_only_for_supporting_items": True},
            needs_clarification=True,
            clarification_question="请补充候选新品的品类、颜色或简短描述。",
        )
    if (
        candidate_input.item_type.strip().casefold() in {"unknown", "other", "item", "新品"}
        and not candidate_input.subtype.strip()
        and not candidate_input.color.strip()
    ):
        return Agent1TaskOutput(
            task_type=route.task_type,
            intent_summary="判断候选新品与当前衣橱的兼容性",
            resolved_target={"candidate_item": candidate_input.model_dump(mode="json")},
            constraints={
                "candidate_is_transient": True,
                "wardrobe_only_for_supporting_items": True,
                "candidate_evidence_incomplete": True,
            },
            needs_clarification=True,
            clarification_question=(
                "当前只有商品标题，无法可靠判断衣橱兼容性。"
                "请补充准确品类，以及颜色、材质或版型中的至少一项。"
            ),
        )
    candidate = candidate_to_catalog_item(candidate_input)
    anchor_slot = infer_slot(candidate.item_type)
    templates = OUTFIT_TEMPLATES.get(anchor_slot, ())
    if not templates:
        return Agent1TaskOutput(
            task_type=route.task_type,
            intent_summary="判断候选新品与当前衣橱的兼容性",
            resolved_target={"candidate_item": candidate_input.model_dump(mode="json")},
            constraints={"candidate_is_transient": True},
            needs_clarification=True,
            clarification_question="暂时无法识别该新品的搭配槽位，请补充准确品类。",
        )
    requested_scenarios = _explicit_usage_scenarios(
        task_input.request,
        route.extracted.get("scenarios"),
    )
    core_slots = {slot for template in templates for slot in template}
    # Compatibility is more useful when it can show a wearable look instead of
    # only one core counterpart. Optional layers and accessories remain
    # supporting evidence; the core template still determines feasibility.
    slots = core_slots | {"outerwear", "bag", "accessory"}
    compatible, compatibility_evidence = _rank_compatibility_support(
        candidate,
        wardrobe,
        slots,
        core_slots=core_slots,
        core_templates=templates,
        wardrobe_retriever=wardrobe_retriever,
        connection=connection,
        context_query=str(route.extracted.get("retrieval_query") or task_input.request),
    )
    query = " ".join(
        value
        for value in (candidate.name, candidate_input.subtype, candidate.description)
        if value
    )
    evidence, entries = retriever.search(query, kind="item", limit=4)
    candidate_subtypes = set(matching_subtypes(candidate))
    candidate_name = _normalized_product_name(candidate.name)
    similar_ranked: list[tuple[float, str, dict[str, Any]]] = []
    for item in wardrobe:
        if item.item_type != candidate.item_type:
            continue
        score = 40.0
        matching_basis = []
        if candidate_subtypes & set(matching_subtypes(item)):
            score += 35.0
            matching_basis.append("subtype_overlap")
        if candidate.color and candidate.color.lower() in item.color.lower():
            score += 25.0
            matching_basis.append("color_overlap")
        same_name = bool(candidate_name and candidate_name == _normalized_product_name(item.name))
        if same_name:
            matching_basis.append("normalized_name_match")
            score = max(score, 75.0)
        # Same broad item type is only the comparison baseline, not enough to
        # call two products similar. Name equality supports comparison, not
        # verified SKU identity or functional redundancy.
        if score >= 65.0:
            comparison = {
                "matching_basis": matching_basis,
                "product_identity_verified": False,
            }
            if same_name:
                comparison["color_comparison"] = {
                    "candidate_color": candidate.color,
                    "candidate_source": "candidate_input",
                    "wardrobe_color": item.color,
                    "wardrobe_source": item.color_source,
                    "status": "same" if candidate.color and candidate.color.casefold() == item.color.casefold()
                    else "different_or_unknown_requires_confirmation",
                }
            similar_ranked.append(
                (score, item.item_id, {**item_summary(item), "similarity_score": score,
                                      "comparison_evidence": comparison})
            )
    similar_ranked.sort(key=lambda value: (
        "normalized_name_match" not in value[2]["comparison_evidence"]["matching_basis"],
        -value[0], value[1],
    ))
    similar_items = [payload for _, _, payload in similar_ranked[:8]]
    all_same_slot_items = [
        item_summary(item)
        for item in wardrobe
        if infer_slot(item.item_type) == anchor_slot and item.item_id != candidate.item_id
    ]
    name_matched_ids = {
        uid for _, uid, payload in similar_ranked
        if "normalized_name_match" in payload["comparison_evidence"]["matching_basis"]
    }
    all_same_slot_items.sort(key=lambda card: (card["item_id"] not in name_matched_ids, card["item_id"]))
    same_slot_items = all_same_slot_items[:8]
    candidate_ids = [
        str(item["item_id"])
        for slot_items in compatible.values()
        for item in slot_items
    ]
    candidate_ids.extend(str(item["item_id"]) for item in similar_items)
    candidate_ids.extend(str(item["item_id"]) for item in same_slot_items)
    return Agent1TaskOutput(
        task_type=route.task_type,
        intent_summary="解析候选新品属性，检索衣橱中的互补单品和相似单品",
        resolved_target={
            "candidate_item": candidate_input.model_dump(mode="json"),
            "candidate_slot": anchor_slot,
        },
        constraints={"candidate_is_transient": True, "never_insert_candidate": True},
        facts={
            "candidate_item": candidate_input.model_dump(mode="json"),
            "candidate_slot": anchor_slot,
            "request": task_input.request,
            "requested_scenarios": requested_scenarios,
            "core_support_slots": sorted(core_slots),
            "available_support_templates": [list(t) for t in templates if all(compatible.get(s) for s in t)],
            "compatible_items_by_slot": compatible,
            "compatibility_evidence": compatibility_evidence,
            "similar_wardrobe_items": similar_items,
            "existing_same_slot_items": same_slot_items,
            "existing_same_slot_count": len(all_same_slot_items),
            "knowledge_entries": entries,
        },
        evidence=evidence,
        candidate_item_ids=list(dict.fromkeys(candidate_ids)),
    )


def _safe_subtype_match(item, subtype: str) -> bool:
    try:
        return item_matches_subtype(item, subtype)
    except ValueError:
        return False


def _target_elements(entry: dict[str, Any]) -> list[dict[str, Any]]:
    explicit = entry.get("target_elements", [])
    if explicit:
        return [dict(element) for element in explicit]
    elements: list[dict[str, Any]] = []
    for item_type in entry.get("preferred_item_types", []):
        elements.append(
            {
                "id": f"type:{item_type}",
                "label": str(item_type),
                "item_types": [item_type],
                "subtypes": [],
                "colors": [],
                "priority": "medium",
                "suggestion": f"补充能体现目标风格的 {item_type} 单品",
            }
        )
    return elements


def _structural_gap_elements(request: str) -> list[dict[str, Any]]:
    """Return narrowly scoped, scenario-specific wardrobe requirements."""
    normalized = request.strip().lower()
    commute_markers = ("通勤", "上班", "职场", "office", "commute", "workwear")
    formal_event_markers = (
        "正式晚宴",
        "晚宴",
        "宴会",
        "black tie",
        "formal dinner",
        "gala",
    )
    if any(marker in normalized for marker in commute_markers):
        return [
            {
                "id": "slot:top",
                "label": "通勤基础上装",
                "item_types": ["top"],
                "subtypes": [],
                "colors": [],
                "priority": "high",
                "suggestion": "补充衬衫、针织衫等可重复组合的通勤基础上装",
            },
            {
                "id": "slot:bottom",
                "label": "通勤基础下装",
                "item_types": ["pants", "skirt", "shorts"],
                "subtypes": [],
                "colors": [],
                "priority": "high",
                "suggestion": "补充西裤、半身裙等可重复组合的通勤基础下装",
            },
            {
                "id": "slot:footwear",
                "label": "通勤鞋履",
                "item_types": ["shoes"],
                "subtypes": [],
                "colors": [],
                "priority": "medium",
                "suggestion": "补充适合长时间穿着的通勤鞋履",
            },
        ]
    if any(marker in normalized for marker in formal_event_markers):
        return [
            {
                "id": "occasion:formal_main",
                "label": "正式晚宴主体服装",
                "item_types": ["dress", "suit", "jumpsuit"],
                "subtypes": [],
                "colors": [],
                "priority": "high",
                "suggestion": "补充正式连衣裙、西装套装或其他晚宴主体服装",
            },
            {
                "id": "occasion:formal_footwear",
                "label": "正式晚宴鞋履",
                "item_types": ["shoes"],
                "subtypes": ["pumps", "loafers", "oxfords", "high_heels"],
                "colors": [],
                "priority": "high",
                "suggestion": "补充与正式服装匹配的皮鞋或正装鞋履",
            },
        ]
    return []


def _general_gap_elements() -> list[dict[str, Any]]:
    """Return a minimal mix-and-match baseline for a general wardrobe audit."""
    return [
        {
            "id": "core:top_variety",
            "label": "可轮换基础上装",
            "item_types": ["top"],
            "minimum_count": 2,
            "priority": "high",
            "suggestion": "补充一件能与现有下装轮换的基础上装",
        },
        {
            "id": "core:bottom_variety",
            "label": "可轮换基础下装",
            "item_types": ["pants", "skirt", "shorts"],
            "minimum_count": 2,
            "priority": "high",
            "suggestion": "补充一件版型或正式度不同的基础下装",
        },
        {
            "id": "core:footwear_variety",
            "label": "可轮换日常鞋履",
            "item_types": ["shoes"],
            "minimum_count": 2,
            "priority": "medium",
            "suggestion": "补充一双与现有鞋履用途不同的日常鞋",
        },
        {
            "id": "core:outerwear",
            "label": "基础外搭层",
            "item_types": ["outwear", "outerwear", "coat", "jacket"],
            "minimum_count": 1,
            "priority": "medium",
            "suggestion": "补充一件适合叠穿和应对温差的基础外套",
        },
    ]


def _scenario_gap_requirements(request: str) -> list[dict[str, Any]]:
    """Return scenario capability gaps without pretending an item is absent."""
    normalized = request.casefold()
    gaps: list[dict[str, Any]] = []
    if any(marker in normalized for marker in ("雨季", "雨天", "防雨", "下雨")):
        for key, label, action in (
            ("outerwear", "防雨外套", "检查外套防水标识、接缝和帽檐，不能仅凭外观判断防水。"),
            ("footwear", "雨天鞋履", "核对鞋面防水说明和湿地防滑性能。"),
            ("spare", "替换层", "清点可换洗的轻便内搭，检查淋湿后能否及时替换。"),
        ):
            gaps.append({"id": f"scenario:rain:{key}", "label": f"{label}待核实",
                         "scenario": "雨季出行", "gap_type": "capability_unverified",
                         "priority": "high", "evidence_status": "unverified",
                         "reason": f"仅凭品类不能确认{label}是否满足雨天出行需求。", "action": action})
    checks = (
        ("warmth", ("冬季保暖", "冬天保暖", "冬天不够暖", "冬天不够穿", "冬季御寒"), "冬季保暖",
         "先核对厚外套和内搭的厚度，再试穿叠搭；若仍觉得冷，优先补保暖中层。"),
        ("layering", ("换季", "季节过渡", "早晚温差"), "换季过渡",
         "用轻外套、能叠穿的上衣和封闭鞋试搭，分别检查早晚保暖和午间减层。"),
        ("travel", ("短途差旅", "短途旅行", "轻装出行"), "短途出行",
         "按行程排出两天搭配，检查同一双鞋和外搭能否复用，再核对行李体积。"),
        ("formal", ("正式活动", "正式场合", "正式晚宴"), "正式活动",
         "按邀请函的着装要求核对服装与鞋履的正式度，先试搭一套完整方案。"),
        ("social", ("周末社交", "小聚", "朋友聚会"), "休闲社交",
         "用同一件上衣分别搭配休闲和约会造型，核对下装与鞋履能否跨场合复用。"),
        ("athleisure", ("运动休闲", "运动风"), "运动休闲",
         "分别试搭运动和日常出行组合，核对鞋履、上衣和下装的活动余量。"),
        ("reuse", ("衣橱精简", "精简衣橱", "精简衣柜", "品类太重复"), "衣橱精简",
         "先按用途合并重复单品，再检查哪些上装、下装或鞋无法组成两套搭配，优先复用再考虑补购。"),
    )
    for key, markers, scenario, action in checks:
        if any(marker in normalized for marker in markers):
            gaps.append({
                "id": f"scenario:{key}", "label": f"{scenario}适配性待核实",
                "scenario": scenario, "gap_type": "capability_unverified",
                "priority": "high", "evidence_status": "unverified",
                "reason": f"仅凭品类数量无法确认现有搭配能否满足{scenario}需求。",
                "action": action,
            })
    rotation_request = "轮换" in normalized or any(marker in normalized for marker in (
        "五天通勤", "一周通勤", "工作周", "workweek", "weekly rotation",
    ))
    if rotation_request:
        gaps.append({
            "id": "scenario:rotation_capacity",
            "label": "目标周期的轮换容量证据缺口",
            "scenario": "多日通勤轮换",
            "gap_type": "capacity_unverified",
            "priority": "high",
            "evidence_status": "unverified",
            "reason": "已有上装、下装和鞋履品类不等于能满足目标周期的换洗、磨损与交叉复用。",
            "action": "先按目标周期排出每日组合并核对换洗频率；若无法覆盖，再优先补充复用率最高的上装或下装。",
        })
    business_trip = any(marker in normalized for marker in (
        "商务差旅", "商务出差", "出差", "business trip",
    ))
    if not business_trip:
        return gaps
    gaps.append({
        "id": "scenario:business_formality",
        "label": "商务场合正式度证据缺口",
        "scenario": "商务差旅",
        "gap_type": "capability_unverified",
        "priority": "high",
        "evidence_status": "unverified",
        "reason": "现有品类统计不能证明服装满足目的地具体商务着装要求。",
        "action": "先确认会议着装要求，再用现有上装、下装、外套和鞋组成至少两套商务方案逐套核对。",
    })
    if "温差" in normalized or "temperature" in normalized:
        gaps.append({
            "id": "scenario:temperature_layering",
            "label": "温差适应能力证据缺口",
            "scenario": "温差较大的商务差旅",
            "gap_type": "capability_unverified",
            "priority": "high",
            "evidence_status": "unverified",
            "reason": "目录能证明存在外套和内搭，但不能证明实际保暖、透气和叠穿效果。",
            "action": "用现有内搭与外套完成一次室内外分层试穿，记录可增减层次及舒适温区。",
        })
    if any(marker in normalized for marker in ("登机箱", "随身行李", "carry-on", "carry on")):
        gaps.append({
            "id": "scenario:carry_on_capacity",
            "label": "登机箱容量与复用能力证据缺口",
            "scenario": "仅携带登机箱的三天商务差旅",
            "gap_type": "capability_unverified",
            "priority": "high",
            "evidence_status": "unverified",
            "reason": "衣橱目录不能证明单品体积、抗皱性及三天交叉复用能力。",
            "action": "按三天行程用现有单品做一次实际装箱，并验证每件核心单品至少能参与两套搭配。",
        })
    return gaps


def _semantic_scenario_gap_requirements(route: TaskRoute) -> list[dict[str, Any]]:
    """Translate router-owned scenario capabilities into auditable gap rows."""
    extracted = route.extracted or {}
    task_spec = extracted.get("task_spec") or {}
    scenarios = [
        str(value).strip()
        for value in (task_spec.get("scenarios") or extracted.get("scenarios") or [])
        if str(value).strip()
    ]
    fit_goals = task_spec.get("fit_goals") or extracted.get("fit_goals") or []
    capability_labels = {
        "comfort": "舒适与支撑能力",
        "mobility": "活动自由度",
        "warmth": "保暖与温差适应能力",
        "breathability": "透气与排汗能力",
        "weather_protection": "天气防护能力",
        "formality": "场合正式度",
    }
    slot_labels = {
        "top": "上装",
        "bottom": "下装",
        "one_piece": "连衣裙",
        "footwear": "鞋履",
        "outerwear": "外套",
        "bag": "包袋",
        "accessory": "配饰",
        "outfit": "整套搭配",
    }
    rows: list[dict[str, Any]] = []
    for raw_goal in fit_goals:
        if not isinstance(raw_goal, dict):
            continue
        if str(raw_goal.get("priority") or "required") != "required":
            continue
        capability = str(raw_goal.get("capability") or "other").strip() or "other"
        slot = str(raw_goal.get("slot") or "outfit").strip() or "outfit"
        slot_label = slot_labels.get(slot, slot)
        goal = str(raw_goal.get("goal") or raw_goal.get("source_text") or "").strip()
        if not goal:
            continue
        label = capability_labels.get(capability, "场景适配能力")
        scenario = "、".join(scenarios) or str(raw_goal.get("source_text") or "目标场景")
        rows.append({
            "id": f"scenario:{capability}:{slot}",
            "label": label,
            "scenario": scenario,
            "gap_type": "capability_unverified",
            "priority": "high",
            "evidence_status": "unverified",
            "reason": (
                f"衣橱品类和数量不能证明{slot_label}已经满足“{goal}”；"
                "需要逐件核对目录或试穿证据。"
            ),
            "action": (
                f"先从现有衣橱筛选能够支持“{goal}”的{slot_label}单品并实际验证；"
                "只有没有合格候选时才列为购买缺口。"
            ),
        })
    return rows


def _analyze_gap(
    task_input: TaskExecutionInput,
    route: TaskRoute,
    wardrobe,
    retriever: KnowledgeRetriever,
) -> Agent1TaskOutput:
    evidence, entries = retriever.search(task_input.request, kind="style", limit=6)
    slot_counts = Counter(infer_slot(item.item_type) for item in wardrobe)
    type_counts = Counter(item.item_type for item in wardrobe)
    color_counts = Counter(item.color.strip().lower() for item in wardrobe if item.color.strip())
    target_elements: list[dict[str, Any]] = []
    covered_elements: list[dict[str, Any]] = []
    missing_elements: list[dict[str, Any]] = []
    if entries:
        target_elements = _target_elements(entries[0])
    structural_elements = _structural_gap_elements(task_input.request)
    scenario_gaps = _scenario_gap_requirements(task_input.request)
    known_scenario_gap_ids = {str(row.get("id") or "") for row in scenario_gaps}
    scenario_gaps.extend(
        row
        for row in _semantic_scenario_gap_requirements(route)
        if str(row.get("id") or "") not in known_scenario_gap_ids
    )
    # A wardrobe audit can always return a bounded structural assessment.
    # Missing scenario details lower confidence; they do not block delivery.
    gap_clarification = ""
    if not entries and not structural_elements and not gap_clarification:
        target_elements = _general_gap_elements()
    existing_element_ids = {str(element.get("id") or "") for element in target_elements}
    target_elements.extend(
        element
        for element in structural_elements
        if str(element.get("id") or "") not in existing_element_ids
    )
    if target_elements:
        for element in target_elements:
            item_types = set(element.get("item_types", []))
            subtypes = set(element.get("subtypes", []))
            colors = {str(value).lower() for value in element.get("colors", [])}
            matches = []
            for item in wardrobe:
                type_match = not item_types or item.item_type in item_types
                subtype_match = not subtypes or any(
                    _safe_subtype_match(item, subtype) for subtype in subtypes
                )
                color_match = not colors or any(
                    color in item.color.lower() for color in colors
                )
                if type_match and subtype_match and color_match:
                    matches.append(item.item_id)
            minimum_count = max(1, int(element.get("minimum_count") or 1))
            payload = {
                **element,
                "coverage_basis": "catalog_category_subtype_color_match",
                "scenario_verified": False,
                "matching_item_ids": matches[:8],
                "current_count": len(matches),
                "minimum_count": minimum_count,
            }
            if len(matches) >= minimum_count:
                # Replenishment priority belongs only to missing elements.
                payload.pop("priority", None)
                payload.pop("suggestion", None)
                covered_elements.append(payload)
            else:
                missing_elements.append(payload)
    target_title = str(entries[0]["title"]) if entries else "整体衣橱覆盖"
    if structural_elements and not entries:
        target_title = (
            "正式场景结构覆盖"
            if any("formal_" in str(element.get("id")) for element in structural_elements)
            else "日常通勤结构覆盖"
        )
    elif scenario_gaps and not entries:
        target_title = "、".join(
            dict.fromkeys(str(row.get("scenario") or "") for row in scenario_gaps)
        ) or "目标场景能力"
    return Agent1TaskOutput(
        task_type=route.task_type,
        intent_summary=(
            f"以 {target_title} 为目标建立需求画像并对比现有衣橱"
            if entries
            else "分析整体衣橱的完整搭配和场景覆盖"
        ),
        resolved_target={
            "analysis_mode": (
                "targeted" if entries or structural_elements or scenario_gaps else "general"
            ),
            "style": target_title if entries else "",
            "scenarios": list(dict.fromkeys(
                str(row.get("scenario") or "") for row in scenario_gaps
                if str(row.get("scenario") or "")
            )),
            "knowledge_entry_ids": [entry["id"] for entry in entries],
        },
        constraints={"no_brand_or_product_hallucination": True, "wardrobe_only": True},
        facts={
            "wardrobe_item_count": len(wardrobe),
            "slot_counts": dict(sorted(slot_counts.items())),
            "item_type_counts": dict(sorted(type_counts.items())),
            "top_colors": color_counts.most_common(8),
            "target_elements": target_elements,
            "covered_elements": covered_elements,
            "missing_elements": missing_elements,
            "scenario_gaps": scenario_gaps,
            "knowledge_entries": entries,
            "coverage_scope": "Structural/category coverage only; scenario suitability and hidden functions remain unverified.",
            "inventory_scope": inventory_scope(wardrobe, []),
            "representative_wardrobe_items": [item_summary(item) for item in diverse_items(wardrobe, 35)],
        },
        evidence=evidence,
        candidate_item_ids=[
            item_id
            for element in covered_elements
            for item_id in element.get("matching_item_ids", [])
        ],
        needs_clarification=bool(gap_clarification),
        clarification_question=gap_clarification,
    )


def _with_inventory_scope(output: Agent1TaskOutput, wardrobe) -> Agent1TaskOutput:
    """All extension tasks share complete counts and explicit sample scope."""
    facts = dict(output.facts)
    facts.setdefault("inventory_scope", inventory_scope(wardrobe, output.candidate_item_ids))
    return output.model_copy(update={"facts": facts})


def analyze_extension_task(
    *,
    database_path: str,
    knowledge_root: Path,
    task_input: TaskExecutionInput,
    route: TaskRoute,
    context_pack: ContextPack,
    knowledge_retriever: KnowledgeRetriever | None = None,
    wardrobe_retriever: Any | None = None,
) -> Agent1TaskOutput:
    """Retrieve facts for one extension task without producing its final answer."""
    retriever = (
        knowledge_retriever
        if knowledge_retriever is not None
        else KnowledgeRetriever(knowledge_root)
    )
    if route.task_type is TaskType.WARDROBE_COMPATIBILITY:
        with database_session(database_path) as connection:
            wardrobe = list_items(connection, task_input.user_id)
            return _with_inventory_scope(_analyze_compatibility(
                task_input,
                route,
                wardrobe,
                retriever,
                wardrobe_retriever=wardrobe_retriever,
                connection=connection,
            ), wardrobe)
    with database_session(database_path) as connection:
        wardrobe = list_items(connection, task_input.user_id)
        if route.task_type in {TaskType.STYLE_ADVICE, TaskType.ITEM_ADVICE}:
            return _with_inventory_scope(_analyze_style_or_item(
                task_input, route, wardrobe, retriever, context_pack,
                wardrobe_retriever=wardrobe_retriever, connection=connection,
            ), wardrobe)
    if route.task_type is TaskType.OUTFIT_MODIFY:
        return _with_inventory_scope(_analyze_modify(database_path, task_input, route, wardrobe, retriever), wardrobe)
    if route.task_type is TaskType.WARDROBE_GAP:
        return _with_inventory_scope(_analyze_gap(task_input, route, wardrobe, retriever), wardrobe)
    raise ValueError(f"Unsupported extension task: {route.task_type.value}")
