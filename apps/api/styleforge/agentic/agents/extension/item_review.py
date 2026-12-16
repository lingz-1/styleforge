"""Review grounded item-advice slates through the shared semantic Critic."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import Any

from styleforge.agentic.outfit_review import BatchOutfitReviewer
from styleforge.agentic.review_policy import revision_survivors
from styleforge.agentic.runtime.agent_runtime import AgentRuntime, ContextLimitError
from styleforge.core.categories import infer_slot
from styleforge.core.rubric import aggregate_score
from styleforge.llm.client import LlmInvalidJson, LlmSchemaViolation, LlmUnavailable
from styleforge.models.agent_tasks import Agent1TaskOutput
from styleforge.models.agentic_contract import ItemSnapshot, OutfitSnapshot
from styleforge.models.task_results import ItemAdviceResult

MAX_ITEM_REVIEW_CANDIDATES = 6
_CORE_DIVERSITY_SLOTS = frozenset({"top", "bottom", "one_piece", "outerwear", "footwear"})


def _core_outfit_signature(
    outfit: dict[str, Any],
    cards: dict[str, dict[str, Any]],
    anchor_id: str,
) -> tuple[str, ...]:
    """Represent structural outfit diversity without counting accessories."""
    core_ids = {
        str(item_id)
        for item_id in outfit.get("item_ids") or []
        if str(item_id) == anchor_id
        or infer_slot(str(cards.get(str(item_id), {}).get("item_type") or ""))
        in _CORE_DIVERSITY_SLOTS
    }
    # Unknown legacy item types must not collapse otherwise distinct candidates.
    return tuple(sorted(core_ids or {str(item_id) for item_id in outfit.get("item_ids") or []}))


def _select_quality_preserving_diversity(
    ranked: list[tuple[int, dict[str, Any]]],
    *,
    target: int,
    cards: dict[str, dict[str, Any]],
    anchor_id: str,
    requested_scenarios: list[str],
    recent_looks: list[list[str]] | None = None,
) -> list[dict[str, Any]]:
    """Satisfy scenario/core coverage before ranking within quality tiers."""
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    seen_scenarios: set[str] = set()
    seen_signatures: set[tuple[str, ...]] = set()
    prior = {_core_outfit_signature({"item_ids": ids}, cards, anchor_id) for ids in recent_looks or []}
    def cost(uid):
        slot = infer_slot(str(cards.get(uid, {}).get("item_type") or ""))
        return 3 if slot in {"top", "bottom", "outerwear", "one_piece"} else 1

    def repetition(row):
        core = _core_outfit_signature(row, cards, anchor_id)
        support = set(core) - {anchor_id}
        return (core in prior, sum(cost(uid) for old in prior for uid in support.intersection(old)))

    if prior:
        if target == 1 and not requested_scenarios:
            # For an explicit follow-up, vary the look without relaxing a hard
            # requirement. Preserve the actual review and its limitations.
            safe = [row for _, row in ranked if row.get("score") is not None
                    and row.get("review_assessment", {}).get("protocol_status") == "valid"
                    and row.get("review_assessment", {}).get("constraint_status") == "satisfied"]
            if safe:
                return [min(safe, key=repetition)]
        ranked = sorted(ranked, key=lambda pair: (
            pair[1].get("review_status") != "approved",
            pair[1].get("score") is None,
            repetition(pair[1]),
        ))

    def overlap(row):
        ids = set(row["item_ids"]) - {anchor_id}
        return sum(cost(uid) for other in selected for uid in ids.intersection(other["item_ids"]))

    tiers: list[tuple[bool, bool]] = []
    for _, outfit in ranked:
        tier = (outfit.get("review_status") != "approved", outfit.get("score") is None)
        if tier not in tiers:
            tiers.append(tier)

    # Multi-scenario slates promise materially different looks. Preserve that
    # hard set-level contract even when a near-duplicate has a higher review
    # score; the lower-quality distinct look remains transparently labelled.
    if requested_scenarios:
        for _, outfit in ranked:
            scenario = str(outfit.get("_assigned_scenario") or "")
            signature = _core_outfit_signature(outfit, cards, anchor_id)
            if not scenario or scenario in seen_scenarios or signature in seen_signatures:
                continue
            selected.append(outfit)
            selected_ids.add(str(outfit.get("outfit_id") or ""))
            seen_scenarios.add(scenario)
            seen_signatures.add(signature)
            if len(selected) >= target:
                return selected

    for tier in tiers:
        cohort = [
            outfit for _, outfit in ranked
            if (outfit.get("review_status") != "approved", outfit.get("score") is None) == tier
        ]
        stages = (
            ((True, True), (True, False), (False, True), (False, False))
            if requested_scenarios
            else ((False, True), (False, False))
        )
        for require_new_scenario, require_new_signature in stages:
            while len(selected) < target:
                eligible = [row for row in cohort
                            if str(row.get("outfit_id") or "") not in selected_ids
                            and (not require_new_scenario or (row.get("_assigned_scenario")
                                 and row["_assigned_scenario"] not in seen_scenarios))
                            and (not require_new_signature or
                                 _core_outfit_signature(row, cards, anchor_id) not in seen_signatures)]
                if not eligible:
                    break
                outfit = min(eligible, key=overlap)
                outfit_id = str(outfit.get("outfit_id") or "")
                scenario = str(outfit.get("_assigned_scenario") or "")
                signature = _core_outfit_signature(outfit, cards, anchor_id)
                selected.append(outfit)
                selected_ids.add(outfit_id)
                if scenario:
                    seen_scenarios.add(scenario)
                seen_signatures.add(signature)
                if len(selected) >= target:
                    return selected
    return selected


def review_item_advice(
    runtime: AgentRuntime,
    state: dict[str, Any],
    agent1: Agent1TaskOutput,
    shipped: dict[str, Any],
    *,
    repair_candidates: Callable[..., tuple[list[dict[str, Any]], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Review a bounded slate with at most one anchor-preserving revision."""
    envelope = shipped["extension_result"]
    result = envelope["result"]
    if envelope["status"] != "completed" or not result.get("sample_outfits"):
        return shipped
    facts = agent1.facts
    cards = {
        str(card["item_id"]): card
        for group in (facts.get("compatible_items_by_slot") or {}).values()
        for card in group
    }
    anchor = facts.get("anchor_item") or {}
    if anchor.get("item_id"):
        cards[str(anchor["item_id"])] = anchor
    outfits = result["sample_outfits"][:MAX_ITEM_REVIEW_CANDIDATES]
    result["sample_outfits"] = outfits
    target = max(1, min(3, int(facts.get("output_target_count") or 3)))
    diagnostics: list[dict[str, Any]] = []
    review_state = dict(state)
    review_state["batch_target_count"] = target
    review_state["fixed_item_ids"] = [str(anchor["item_id"])] if anchor.get("item_id") else []
    requested_scenarios = [str(value) for value in facts.get("requested_scenarios") or [] if str(value)]
    intent = shipped.get("user_intent") or state.get("user_intent")
    preference: dict[str, int] = {}
    excluded_after_comparison: set[str] = set()

    def is_revision_actionable(outfit: dict[str, Any]) -> bool:
        """Separate missing product evidence from a replaceable visible-fit miss."""
        action = outfit.get("review_assessment", {}).get("next_action")
        if action != "gather_evidence":
            return True
        current_ids = set(outfit.get("item_ids") or [])
        for raw_goal in state.get("semantic_fit_goals") or []:
            goal = raw_goal if isinstance(raw_goal, dict) else raw_goal.model_dump(mode="json")
            if goal.get("priority") != "required" or goal.get("evidence_basis") != "visible_assessment":
                continue
            slot = str(goal.get("slot") or "")
            groups = facts.get("compatible_items_by_slot") or {}
            alternatives = (
                [card for cards_in_slot in groups.values() for card in cards_in_slot]
                if slot == "outfit"
                else list(groups.get(slot) or [])
            )
            if any(str(card.get("item_id") or "") not in current_ids for card in alternatives):
                return True
        return False

    def review_slate(slate, *, phase, retained=None, previous=None):
        # A generator's scores and approvals never constitute review evidence.
        for outfit in slate:
            outfit.update(score=None, score_source="unscored", review_status="unreviewed",
                          dimension_scores={}, review_feedback="", review_evidence="", review_assessment={})
        candidates = []
        assignments = []
        for index, outfit in enumerate(slate):
            ids = outfit["item_ids"]
            if any(uid not in cards for uid in ids):
                raise ValueError("单品审校缺少权威衣物事实")
            snapshots = [ItemSnapshot.model_validate(cards[uid]) for uid in ids]
            candidates.append({"item_ids": list(ids), "outfit": OutfitSnapshot(
                outfit_id=outfit["outfit_id"], item_ids=list(ids), items=snapshots,
            )})
            if requested_scenarios:
                reasoning = str(outfit.get("reasoning") or "")
                assigned = next((scene for scene in requested_scenarios if scene in reasoning), "")
                assigned = str(outfit.get("_assigned_scenario") or assigned
                               or requested_scenarios[index % len(requested_scenarios)])
                outfit["_assigned_scenario"] = assigned
                assignments.append(assigned)
        slate_review_state = dict(review_state)
        if assignments:
            slate_review_state["candidate_scenario_assignments"] = assignments
            slate_review_state["requested_scenarios"] = requested_scenarios
        reviews = BatchOutfitReviewer(runtime, diagnostics).review(
            slate_review_state, candidates, intent, phase=phase, retained=retained, previous=previous,
        )
        if reviews is None:
            raise ValueError("单品审校未完整覆盖候选序号")
        diagnostic_reviews = {
            row["candidate_index"]: row for row in diagnostics[-1].get("reviews", [])
        }
        for index, (outfit, candidate, review) in enumerate(zip(slate, candidates, reviews), 1):
            outfit["review_assessment"] = candidate.get("_review_assessment", {})
            if candidate.get("_review_fact_status") != "verified":
                outfit["review_feedback"] = "；".join(review.issues)
                continue
            scores = review.dimension_scores.model_dump() if review.dimension_scores else {}
            if not scores:
                continue
            outfit.update(
                score=aggregate_score(scores, state.get("evaluation_weights")),
                score_source="critic", dimension_scores=scores,
                review_status="approved" if review.approved else "rejected",
                review_feedback=review.feedback or "；".join(review.issues),
                review_evidence=diagnostic_reviews.get(index, {}).get("evidence_summary", ""),
                review_assessment=candidate.get("_review_assessment", {}),
            )
            preference[outfit["outfit_id"]] = candidate.get("_critic_preference_rank", index)
        cohorts = {candidate.get("_critic_review_cohort") for candidate in candidates}
        comparable = (all(candidate.get("_review_fact_status") == "verified" for candidate in candidates)
                      and len(cohorts) == 1 and None not in cohorts)
        return reviews, comparable

    try:
        review_slate(outfits, phase="item_advice")
        approved = [row for row in outfits if row["review_status"] == "approved"]
        rejected = sorted(
            (row for row in outfits if row["review_status"] == "rejected" and row["review_feedback"]
             and is_revision_actionable(row)),
            key=lambda row: -(row["score"] or 0),
        )
        needed = target - len(approved)
        revision = {"status": "not_needed", "max_rounds": 1, "needed_count": max(0, needed)}
        if needed > 0 and rejected and repair_candidates is not None:
            if not runtime.can_afford_calls(2, agents=("item_advice_revision", "critic_batch")):
                revision["status"] = "budget_skipped"
            else:
                try:
                    repaired, generation = repair_candidates(
                        needed=needed, rejected=rejected[:needed], retained=approved, attempted=outfits,
                    )
                    revision.update(generation)
                    if repaired:
                        baseline = rejected[:needed]
                        for original, revised in zip(baseline, repaired):
                            if original.get("_assigned_scenario"):
                                revised["_assigned_scenario"] = original["_assigned_scenario"]
                        comparison = [*deepcopy(baseline), *repaired]
                        reviews, comparable = review_slate(
                            comparison, phase="item_advice_revision", retained=approved, previous=outfits,
                        )
                        if comparable:
                            winners = revision_survivors(
                                reviews, len(baseline), state.get("evaluation_weights"),
                                assessments=[row.get("review_assessment", {}) for row in comparison],
                                scenarios=([row.get("_assigned_scenario", "") for row in comparison]
                                           if requested_scenarios else None),
                            )
                            for original, reviewed in zip(baseline, comparison):
                                original.update(reviewed)
                            outfits.extend(repaired)
                            excluded_after_comparison.update(row["outfit_id"] for index, row in enumerate(comparison)
                                                             if index not in winners)
                            revision.update(status="reviewed", verified_count=len(repaired),
                                            compared_count=len(comparison),
                                            selected_revision_count=sum(index >= len(baseline) for index in winners),
                                            policy="same_cohort_constraints_approval_score_original_on_tie")
                        else:
                            revision.update(status="comparison_failed_preserved_original", verified_count=0)
                    else:
                        revision["status"] = "no_valid_candidates"
                except (
                    LlmUnavailable,
                    LlmInvalidJson,
                    LlmSchemaViolation,
                    ContextLimitError,
                    ValueError,
                ) as error:
                    revision.update(status="failed", error_type=type(error).__name__)
        elif needed > 0:
            revision["status"] = "no_verified_feedback" if not rejected else "not_configured"
        if repair_candidates is not None:
            result["quality_revision"] = revision
        # Approval takes priority; absolute score precedes the Critic's tie-break.
        # Relative preferences cannot be compared between separate review calls.
        use_preference = not result.get("quality_revision", {}).get("verified_count")
        ranked = sorted(((index, outfit) for index, outfit in enumerate(outfits)
                         if outfit["outfit_id"] not in excluded_after_comparison), key=lambda row: (
            row[1]["review_status"] != "approved",
            row[1]["score"] is None,
            -(row[1]["score"] or 0),
            preference.get(row[1]["outfit_id"], row[0] + 1) if use_preference else row[0],
            row[0],
        ))
        result["sample_outfits"] = _select_quality_preserving_diversity(
            ranked,
            target=target,
            cards=cards,
            anchor_id=str(anchor.get("item_id") or ""),
            requested_scenarios=requested_scenarios,
            recent_looks=facts.get("recent_item_looks"),
        )
        result["review_status"] = (
            "completed" if all(outfit["review_status"] != "unreviewed" for outfit in result["sample_outfits"])
            else "partial"
        )
    except (
        LlmUnavailable,
        LlmInvalidJson,
        LlmSchemaViolation,
        ContextLimitError,
        ValueError,
    ) as error:
        result["review_status"] = "unavailable"
        result["sample_outfits"] = outfits[:target]
        diagnostics.append({"status": "failed", "error_type": type(error).__name__})
    final_outfits = result["sample_outfits"]
    final_item_ids = {
        str(uid) for outfit in final_outfits for uid in outfit.get("item_ids") or []
        if str(uid) != str(anchor.get("item_id") or "")
    }
    result["compatible_items_by_slot"] = {
        slot: [card for card in group if str(card.get("item_id") or "") in final_item_ids]
        for slot, group in (result.get("compatible_items_by_slot") or {}).items()
        if any(str(card.get("item_id") or "") in final_item_ids for card in group)
    }
    for outfit in final_outfits:
        outfit.pop("_assigned_scenario", None)
        if outfit["review_evidence"]:
            outfit["reasoning"] = outfit["review_evidence"]
        if outfit["review_status"] != "approved":
            outfit["reasoning"] = (outfit["review_evidence"] or "已从当前衣柜组成候选，尚不能确认满足全部要求。")
            if outfit["review_feedback"]:
                outfit["reasoning"] += " 建议：" + outfit["review_feedback"]
    result["candidate_selection"] = {
        "candidate_pool_count": len(outfits),
        "reviewed_pool_count": sum(outfit["review_status"] != "unreviewed" for outfit in outfits),
        "returned_count": len(final_outfits),
        "approved_returned_count": sum(outfit["review_status"] == "approved" for outfit in final_outfits),
        "ranking": (
            "scenario_and_core_coverage_then_quality_tier_then_weighted_score_then_stable_order"
            if result.get("quality_revision", {}).get("verified_count")
            else "scenario_and_core_coverage_then_quality_tier_then_weighted_score_then_preference"
        ),
        "returned_core_signature_count": len({
            _core_outfit_signature(outfit, cards, str(anchor.get("item_id") or ""))
            for outfit in final_outfits
        }),
    }
    if any(outfit["review_status"] != "approved" for outfit in final_outfits):
        result["limitations"] = list(dict.fromkeys([
            *(result.get("limitations") or []),
            "部分搭配还有不确定的地方，建议先试穿。分数仅供参考。",
        ]))
    result["quality_review"] = diagnostics
    request_context = (
        f"针对请求“{str(facts.get('user_request') or state.get('request') or '')[:120]}”，"
        if result.get("generation_mode") == "deterministic_grounded_fallback" else ""
    )
    result["summary"] = (
        f"{request_context}用{anchor.get('name') or '这件单品'}可以这样搭，共 {len(final_outfits)} 套。"
    )
    if facts.get("recent_item_looks") and final_outfits and all(
        sorted(row["item_ids"]) in facts["recent_item_looks"] for row in final_outfits
    ):
        result["summary"] += "这次没找到更合适的新组合，沿用了之前的搭配。"
    envelope["summary"] = result["summary"]
    envelope["result"] = ItemAdviceResult.model_validate(result).model_dump(mode="json")
    return shipped
