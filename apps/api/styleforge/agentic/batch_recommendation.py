"""Bounded multi-candidate Agent loop for ordinary wardrobe recommendations.

One Batch Stylist model turn emits several independent ``modify_outfit`` tool
calls. The deterministic environment executes every call from the same empty
base draft, then one Batch Critic call reviews the whole slate. Rejected or
missing candidates get at most one batched revision round.
"""

from __future__ import annotations

from itertools import product
from typing import Any
from copy import deepcopy

from styleforge.agentic.agentic_contract import AgentHandoffResult, StylistDecision
from styleforge.agentic.outfit_review import BatchOutfitReviewer
from styleforge.agentic.intent_constraints import (
    cold_weather_item_conflict,
    desired_features_for_request,
    explicit_feature_requirements,
    is_professional_request,
    is_rain_request,
    item_feature_evidence,
    missing_feature_requirements,
    missing_required_slots,
    professional_item_signal,
    professional_style_risk,
    rain_item_risk,
    requires_professional_core_evidence,
)
from styleforge.agentic.runtime.agent_runtime import AgentRuntime, ContextLimitError
from styleforge.agentic.tools.local_tools import (
    AGENT_CRITIC_BATCH,
    AGENT_STYLIST_BATCH,
)
from styleforge.core.categories import infer_slot
from styleforge.models.agentic_contract import (
    ModifyOp,
    ModifyPlan,
    ReviewDimensionScores,
    ReviewResult,
)
from styleforge.services.candidate_scoring import calibrate_context_score, score_harness_candidate
from styleforge.services.requirement_evidence import (
    ProductEvidenceRuntimeContext,
    select_product_evidence_candidates,
)
from styleforge.services.wardrobe_scope import diverse_items
from styleforge.orchestration.semantic_constraints import (
    item_satisfies_constraints,
    product_verification_terms,
    semantic_capability_covers_feature,
    semantic_constraint_issues,
    slot_choice_issues,
)


MAX_BATCH_ROUNDS = 2
MAX_BATCH_SLATE = 6
MAX_BATCH_CONTEXT_ITEMS = 32
_OPTIONAL_DIVERSITY_SLOTS = {"accessory", "bag"}


def _constraint_safe_degraded_candidate(
    entry: dict[str, Any],
    *,
    allow_unknown_product_evidence: bool = False,
) -> bool:
    """Allow low-quality fallback only after deterministic constraint verification."""
    assessment = entry.get("_review_assessment")
    return bool(
        entry.get("_review_fact_status") == "verified"
        and isinstance(assessment, dict)
        and assessment.get("protocol_status") == "valid"
        and assessment.get("constraint_status") in (
            {"satisfied", "unknown"}
            if allow_unknown_product_evidence
            else {"satisfied"}
        )
    )


_WALKING_TRAVEL_MARKERS = (
    "适合步行", "城市旅行", "城市旅游", "旅行", "旅游", "walking", "city trip", "travel",
)
_WALKING_POSITIVE_FEATURES = frozenset(
    {"comfortable", "cushioned", "casual", "practical", "sport", "minimal"}
)
_WALKING_CORE_POSITIVE_MARKERS = (
    "cotton", "linen", "jersey", "knit", "stretch", "sweatshirt",
    "oversized", "relaxed", "pocket", "jean", "denim", "轻量", "弹力",
    "棉", "亚麻", "针织", "卫衣", "宽松", "口袋", "牛仔",
)
_WALKING_CORE_RISK_MARKERS = (
    "bodycon", "mini dress", "crochet", "lace blouse", "sheer",
    "off-the-shoulder", "off shoulder", "metallic", "tweed", "dry clean",
    "sequin", "heavily distressed", "corset", "ultra wide", "紧身迷你",
    "蕾丝衬衫", "透视", "露肩", "金属", "粗花呢", "干洗", "亮片",
    "重度破洞", "超宽腿",
)
_TRAVEL_BAG_POSITIVE_MARKERS = (
    "crossbody", "backpack", "tote", "bucket bag", "hobo", "shoulder bag",
    "斜挎", "双肩", "托特", "水桶包", "单肩包",
)
_TRAVEL_BAG_RISK_MARKERS = (
    "clutch", "minaudiere", "exotic", "ostrich", "patent leather",
    "手拿包", "晚宴包", "鸵鸟皮", "漆皮",
)
_COLD_CORE_POSITIVE_MARKERS = (
    "long sleeve", "long-sleeve", "full length", "full-length", "trouser",
    "corduroy", "sweater", "jumper", "turtleneck", "knit", "wool",
    "cashmere", "fleece", "thermal", "长袖", "长裤", "针织", "毛衣",
    "高领", "羊毛", "羊绒", "灯芯绒", "抓绒",
)
_COLD_CORE_RISK_MARKERS = (
    "crop top", "cropped top", "cropped trouser", "cropped pant", "capri",
    "7/8", "three-quarter", "ripped", "distressed", "destroyed", "frayed",
    "cutout", "cut-out", "off-the-shoulder", "off shoulder", "sleeveless",
    "mini skirt", "mini dress", "sheer", "露腰", "露肩", "无袖", "七分",
    "九分", "破洞", "磨边", "镂空", "迷你裙", "超短裙", "透视",
)
_FORMAL_EVENT_MARKERS = (
    "正式", "晚宴", "宴会", "礼服", "formal", "gala", "banquet", "black tie",
)
_FORMAL_POSITIVE_MARKERS = (
    "satin", "silk", "leather", "tailored", "tuxedo", "blazer", "trouser",
    "pump", "heel", "bootie", "clutch", "缎面", "真丝", "皮革", "西装",
    "礼服", "高跟", "手拿包",
)
_FORMAL_RISK_MARKERS = (
    "jeans", "denim", "slipper", "slide", "sneaker", "trainer", "hoodie",
    "sweatshirt", "牛仔", "拖鞋", "运动鞋", "卫衣",
)


def _is_walking_travel_request(request: str) -> bool:
    text = (request or "").lower()
    return any(marker in text for marker in _WALKING_TRAVEL_MARKERS)


def _is_formal_event_request(request: str) -> bool:
    text = (request or "").lower()
    return any(marker in text for marker in _FORMAL_EVENT_MARKERS)


def _has_semantic_walking_goal(fit_goals: list[Any] | tuple[Any, ...] | None) -> bool:
    """Use the LLM-owned TaskSpec instead of re-parsing request wording."""

    markers = {
        "walking", "walk", "cushioned", "comfort", "comfortable", "support",
        "步行", "耐走", "好走", "缓震", "支撑",
    }
    for goal in fit_goals or ():
        value = goal if isinstance(goal, dict) else getattr(goal, "model_dump", lambda: {})()
        if str(value.get("slot") or "") != "footwear":
            continue
        text = " ".join(
            [
                str(value.get("goal") or ""),
                str(value.get("source_text") or ""),
                *[str(term) for term in value.get("verification_terms") or []],
            ]
        ).lower()
        if any(marker in text for marker in markers):
            return True
    return False


def _is_walking_context(request: str, fit_goals: list[Any] | tuple[Any, ...] | None) -> bool:
    return _has_semantic_walking_goal(fit_goals) or _is_walking_travel_request(request)


def _item_text(item: Any) -> str:
    return " ".join(
        str(value or "").lower()
        for value in (
            getattr(item, "item_type", ""),
            getattr(item, "name", ""),
            getattr(item, "description", ""),
        )
    )


def _walking_item_signal(
    item: Any,
    evidence: set[str] | None = None,
) -> tuple[int, int]:
    """Return literal long-walk utility and risk evidence for one item."""

    slot = infer_slot(str(getattr(item, "item_type", "")))
    text = _item_text(item)
    evidence = evidence if evidence is not None else item_feature_evidence(item)
    positive = len(_WALKING_POSITIVE_FEATURES & evidence)
    risk = 0
    if slot in {"top", "bottom", "one_piece"}:
        positive += sum(marker in text for marker in _WALKING_CORE_POSITIVE_MARKERS)
        risk += 2 * sum(marker in text for marker in _WALKING_CORE_RISK_MARKERS)
        risk += int("high_heels" in evidence) * 3
    elif slot == "bag":
        if any(marker in text for marker in ("crossbody", "backpack", "斜挎", "双肩")):
            positive += 4
        else:
            positive += 2 * sum(
                marker in text for marker in _TRAVEL_BAG_POSITIVE_MARKERS
            )
        risk += 2 * sum(marker in text for marker in _TRAVEL_BAG_RISK_MARKERS)
    return positive, risk


def _cold_scene_item_signal(item: Any, evidence: set[str]) -> tuple[int, int]:
    """Rank visible cold-scene suitability without claiming hidden warmth."""

    slot = infer_slot(str(getattr(item, "item_type", "")))
    if slot not in {"top", "bottom", "one_piece", "outerwear"}:
        return 0, 0
    text = _item_text(item)
    positive = int("warm" in evidence) * 4
    positive += sum(marker in text for marker in _COLD_CORE_POSITIVE_MARKERS)
    risk = sum(marker in text for marker in _COLD_CORE_RISK_MARKERS)
    if slot == "outerwear":
        positive += int(any(marker in text for marker in ("coat", "parka", "jacket", "大衣", "外套")))
    return positive, risk




def _item_allowed_for_batch(request: str, item: Any) -> bool:
    professional = is_professional_request(request)
    if professional and professional_item_signal(item)[1] > 0:
        return False
    if cold_weather_item_conflict(request, item):
        return False
    slot = infer_slot(str(getattr(item, "item_type", "")))
    evidence = item_feature_evidence(item)
    requirements = explicit_feature_requirements(request)
    for requirement in requirements:
        if requirement.slot is not None and requirement.slot != slot:
            continue
        if requirement.prohibited and requirement.feature in evidence:
            return False
        if (
            not requirement.prohibited
            and requirement.slot == slot
            and requirement.feature
            in {"comfortable", "sport", "cushioned", "waterproof", "non_slip"}
            and requirement.feature not in evidence
        ):
            return False
    return True


def batch_core_capacity(items: list[Any], request: str = "") -> int:
    """Conservatively count complete cores that satisfy literal constraints."""
    slots: dict[str, int] = {}
    for item in items:
        if not _item_allowed_for_batch(request, item):
            continue
        slot = infer_slot(str(getattr(item, "item_type", "")))
        slots[slot] = slots.get(slot, 0) + 1
    footwear = slots.get("footwear", 0)
    return footwear * (
        slots.get("one_piece", 0)
        + slots.get("top", 0) * slots.get("bottom", 0)
    )


def batch_prefetch_is_complete(
    items: list[Any],
    target_candidates: int,
    request: str = "",
) -> bool:
    """Whether prefetch can support a genuinely distinct no-search slate."""
    return (
        target_candidates > 1
        and batch_core_capacity(items, request) >= target_candidates
    )




class BatchRecommendationRunner:
    """Run a two-round maximum Stylist→Environment→Critic batch loop."""

    def __init__(self, runtime: AgentRuntime, environment: Any) -> None:
        self.runtime = runtime
        self.environment = environment
        self._candidate_pool_cache: dict[
            tuple[str, tuple[str, ...] | None, tuple[str, ...]],
            tuple[dict[str, list[Any]], list[list[Any]]],
        ] = {}
        self.review_diagnostics: list[dict[str, Any]] = []

    def invoke(
        self,
        state: dict[str, Any],
        *,
        target_candidates: int,
    ) -> dict[str, Any] | None:
        state = dict(state)
        runtime_failed_tool_calls_before = int(self.runtime.failed_tool_calls)
        self.review_diagnostics = []
        state.setdefault("environment_facts", getattr(self.environment, "facts", None))
        target = max(2, min(3, int(target_candidates)))
        state["batch_target_count"] = target
        approved: list[dict[str, Any]] = []
        degraded_pool: list[tuple[dict[str, Any], ReviewResult]] = []
        feedback_parts: list[str] = []
        intent: Any = state.get("user_intent")
        last_review: ReviewResult | None = None
        trace: list[dict[str, Any]] = []
        walking_travel = _is_walking_context(
            str(state.get("request") or ""),
            state.get("semantic_fit_goals") or [],
        )
        required_fit_goals = [
            goal for goal in state.get("semantic_fit_goals") or []
            if str(self._value(goal, "priority", "required")) == "required"
        ]
        allow_unknown_product_evidence = bool(required_fit_goals) and all(
            str(self._value(goal, "evidence_basis", "visible_assessment"))
            == "product_verification"
            for goal in required_fit_goals
        )
        initial_facts = state.get("environment_facts")
        original_ids = [item.item_id for item in getattr(initial_facts, "request_candidates", [])]
        state["environment_facts"] = self._expanded_candidate_facts(state)
        generation_contexts: list[dict[str, Any]] = []
        round_diagnostics: list[dict[str, Any]] = []
        # A capsule must not be steered into novelty-first core blueprints.
        core_blueprints = self._diverse_core_blueprints(state, target)
        # Inventory capacity does not establish scene quality. Core variation
        # is a soft tie-breaker; only exact outfit duplicates are disallowed.
        enforce_core_diversity = False
        style_accent_goal = self._style_accent_goal(state)
        walking_travel_goal = self._walking_travel_goal(state)
        visual_competition = self._has_visual_facts()
        competitive_slate = walking_travel or visual_competition
        revision_baseline: list[dict[str, Any]] = []
        failed_revision_signatures: set[tuple[str, ...]] = set()

        for round_index in range(MAX_BATCH_ROUNDS):
            needed = target - len(approved)
            if needed <= 0:
                break
            # Enriched inventories support a bounded Agent-authored slate.
            # Later rounds repair only the missing final candidates.
            generation_count = min(MAX_BATCH_SLATE, target * 2) if competitive_slate and not round_index else needed
            if round_index:
                generation_count = len(revision_baseline)
                state["batch_revision_retrieval"] = self._retrieve_revision_alternatives(
                    state, revision_baseline,
                )
                state["environment_facts"] = self._expanded_candidate_facts(
                    state, [*revision_baseline, *approved]
                )
            context_ids = [item.item_id for item in state["environment_facts"].request_candidates]
            generation_contexts.append({
                "round": round_index + 1, "item_ids": context_ids,
                "original_count": len(original_ids), "visible_count": len(context_ids),
                "added_count": len(set(context_ids) - set(original_ids)),
                "slot_coverage": state.get("batch_context_slot_coverage") or {},
                "product_evidence": state.get("batch_context_product_evidence") or {},
                "revision_retrieval": state.get("batch_revision_retrieval") or {},
            })
            round_state = dict(state)
            round_diagnostic: dict[str, Any] = {
                "round": round_index + 1, "needed_count": needed, "status": "started",
                "generation_target_count": generation_count,
                "invalid_candidates": [],
            }
            round_diagnostics.append(round_diagnostic)
            round_state.update(
                {
                    "batch_candidate_mode": True,
                    "batch_drafts": [],
                    "working_draft": state.get("base_draft"),
                    "candidates": list(approved),
                    "user_intent": intent,
                    "batch_revision_context": ({
                        "needed_count": needed,
                        "attempted_item_sets": [list(ids) for ids in dict.fromkeys(
                            tuple(entry.get("item_ids") or [])
                            for entry in [*approved, *(entry for entry, _ in degraded_pool)]
                        )][:12],
                        "targets": (
                            (state.get("batch_revision_retrieval") or {}).get("targets")
                            or [self._revision_target(entry) for entry in revision_baseline]
                        ),
                    } if round_index else None),
                    "goal": (
                        f"本轮一次生成 {generation_count} 套完整候选供审校比较；最终只返回最佳 {target} 套。"
                        "优先保证场景适配，再保证方向差异。"
                        + (
                            "程序可行核心参考（均来自本轮预取候选）："
                            + "；".join(
                                f"方向{index}=" + ",".join(item_ids)
                                for index, item_ids in enumerate(core_blueprints, 1)
                            )
                            + (
                                "。首轮优先按不同方向分配核心单品；若替换其中单品，仍须保持核心组合明显不同。"
                                if enforce_core_diversity
                                else "。优先适配度，允许跨套复用合适的核心单品；各套至少变化一件单品。"
                            )
                            if round_index == 0 and core_blueprints
                            else ""
                        )
                        + (style_accent_goal if round_index == 0 else "")
                        + (walking_travel_goal if round_index == 0 else "")
                    ),
                    "gate_feedback": "；".join(feedback_parts[-6:]),
                }
            )
            call = self.runtime.call(
                AGENT_STYLIST_BATCH,
                round_state,
                decision_model=StylistDecision,
                allow_protocol_retry=not bool(round_index),
            )
            if call.protocol_error is not None:
                round_diagnostic["status"] = "protocol_error"
                feedback_parts = ["批量 Stylist 输出未通过协议校验"]
                break
            trace.append(call.trace)
            round_diagnostic["tool_call_count"] = len(call.tool_uses)
            if not call.tool_uses:
                round_diagnostic["status"] = "no_tool_calls"
                feedback_parts = ["批量 Stylist 未返回可执行候选"]
                break

            tool_failures: list[str] = []
            draft_targets: list[int] = []
            for tool_index, tool_use in enumerate(call.tool_uses[:generation_count]):
                previous_draft_count = len(round_state.get("batch_drafts") or [])
                result = self.runtime.execute_tool(
                    tool_use.name,
                    tool_use.arguments,
                    state=round_state,
                )
                if result.status != "ok":
                    tool_failures.append(result.observation)
                    continue
                round_state.update(result.state_updates or {})
                draft_targets.extend([tool_index] * (
                    len(round_state.get("batch_drafts") or []) - previous_draft_count
                ))
                intent = round_state.get("user_intent") or intent
            if len(call.tool_uses) != generation_count:
                tool_failures.append(
                    f"本轮需要 {generation_count} 套候选，但 Agent 发出了 {len(call.tool_uses)} 个工具调用"
                )

            valid_entries: list[dict[str, Any]] = []
            seen = {
                tuple(sorted(item.get("item_ids") or []))
                for item in [*approved, *(entry for entry, _ in degraded_pool)]
            }
            seen_core = {
                self._core_signature(item["outfit"].items)
                for item in approved
                if item.get("outfit") is not None
            }
            for draft_index, draft in enumerate(round_state.get("batch_drafts") or []):
                issues = self._validation_issues(
                    state,
                    draft,
                    seen,
                    seen_core,
                    enforce_core_diversity=enforce_core_diversity,
                )
                target_index = draft_targets[draft_index]
                if round_index and target_index < len(revision_baseline):
                    issues.extend(self._revision_contract_issues(
                        revision_baseline[target_index], draft.outfit,
                    ))
                if issues:
                    round_diagnostic["invalid_candidates"].append(
                        self._validation_feedback(state, draft, issues)
                    )
                    tool_failures.extend(issues)
                    continue
                signature = tuple(sorted(draft.outfit.item_ids))
                seen.add(signature)
                seen_core.add(self._core_signature(draft.outfit.items))
                valid_entries.append(
                    {
                        "status": "STAGED",
                        "run_id": state.get("run_id", ""),
                        "outfit": draft.outfit,
                        "item_ids": list(draft.outfit.item_ids),
                        "environment_valid": True,
                    }
                )

            round_diagnostic["agent_valid_candidate_count"] = len(valid_entries)
            round_diagnostic["grounded_fill_count"] = 0
            # Give structurally invalid proposals one bounded repair even when
            # none survived. A zero-valid slate often comes from one malformed
            # tool plan plus related omissions; silently dropping straight to
            # infeasible makes that recoverable input error look terminal.
            if (
                not round_index
                and round_diagnostic["invalid_candidates"]
            ):
                repaired, repair_diagnostic = self._repair_invalid_candidates(
                    state, round_state, round_diagnostic["invalid_candidates"],
                    valid_entries, generation_count, seen, seen_core, trace,
                    enforce_core_diversity=enforce_core_diversity,
                )
                valid_entries.extend(repaired)
                round_diagnostic["validation_repair"] = repair_diagnostic
            if round_index == 0 and len(valid_entries) < generation_count:
                fill_target = generation_count
                filled = self._deterministic_fill(
                    state,
                    [*approved, *valid_entries],
                    target=fill_target,
                    # Only missing proposals are filled from real inventory;
                    # all fillers still require the same Critic review.
                    enforce_core_diversity=(
                        enforce_core_diversity and not walking_travel
                    ),
                )
                for entry in filled:
                    entry["status"] = "STAGED"
                    entry.pop("review", None)
                valid_entries.extend(filled)
                round_diagnostic["grounded_fill_count"] = len(filled)

            round_diagnostic["valid_candidate_count"] = len(valid_entries)
            round_diagnostic["tool_failure_count"] = len(tool_failures)
            if not valid_entries:
                round_diagnostic["status"] = "no_valid_candidates"
                if round_index:
                    failed_revision_signatures.update(
                        tuple(sorted(entry.get("item_ids") or []))
                        for entry in revision_baseline
                    )
                feedback_parts = tool_failures or ["本轮没有生成可校验的完整候选"]
                continue

            review_start = len(self.review_diagnostics)
            prior_approved_count = len(approved)
            baseline_ids = {tuple(sorted(entry["item_ids"])) for entry in revision_baseline}
            # Transactional copies include EVERY old candidate still eligible
            # for terminal fallback, not only the approved subset.
            retained_entries = deepcopy([
                *approved,
                *(entry for entry, _ in degraded_pool
                  if tuple(sorted(entry["item_ids"])) not in baseline_ids),
            ]) if round_index else []
            review_entries = (
                [*retained_entries, *deepcopy(revision_baseline), *valid_entries]
                if round_index else valid_entries
            )
            try:
                reviews = self._review_batch(
                    state, review_entries, intent,
                    phase="candidate_pool" if round_index == 0 else "revision",
                    # A revision cohort must rescore every candidate that can
                    # reach the final ranking. Passing retained entries only as
                    # context would leave scores from different LLM cohorts
                    # incomparable.
                    retained=[] if round_index else approved,
                    previous=[entry for entry, _ in degraded_pool],
                )
            except Exception as error:  # noqa: BLE001 - preserve grounded candidates
                reviews = None
                self._record_review_failure(review_start, len(valid_entries), error)
                feedback_parts = [f"批量 Critic 不可用：{type(error).__name__}"]
            if round_index:
                # Compare old and new in one cohort; never overwrite the
                # original pool when comparison is incomplete or mixed.
                retained_count = len(retained_entries)
                cohorts = {entry.get("_critic_review_cohort") for entry in review_entries}
                comparable = (reviews is not None and len(reviews) == len(review_entries)
                              and all(entry.get("_review_fact_status") == "verified" for entry in review_entries)
                              and len(cohorts) == 1 and None not in cohorts)
                if not comparable:
                    round_diagnostic["status"] = "comparison_failed_preserved_original"
                    break
                refreshed_approved: list[dict[str, Any]] = []
                demoted_retained: list[tuple[dict[str, Any], ReviewResult]] = []
                demoted_approved_count = sum(not r.approved for r in reviews[:prior_approved_count])
                for entry, review in zip(
                    retained_entries, reviews[:retained_count], strict=True,
                ):
                    entry["review"] = review.model_dump(mode="json")
                    entry["_review_source"] = "critic"
                    if review.approved:
                        refreshed_approved.append(entry)
                    else:
                        demoted_retained.append((entry, review))
                approved = refreshed_approved
                # Commit only this cohort. Originals remain untouched if the
                # review above fails; no stale rejected score can re-enter.
                degraded_pool = demoted_retained

                comparison_entries = review_entries[retained_count:]
                comparison_reviews = reviews[retained_count:]
                # Compare each rejected baseline with its revisions in the
                # same cohort. A revision must be strictly better; the
                # original survives a tie so a no-op repair cannot replace it.
                baseline_count = len(revision_baseline)
                winners = sorted(
                    range(len(comparison_entries)),
                    key=lambda index: (
                        comparison_entries[index].get(
                            "_review_assessment", {}
                        ).get("constraint_status") == "satisfied",
                        comparison_reviews[index].approved,
                        self._candidate_quality(
                            {
                                **comparison_entries[index],
                                "review": comparison_reviews[index].model_dump(mode="json"),
                            },
                            state.get("evaluation_weights"),
                            request=str(state.get("request") or ""),
                        ),
                        index < baseline_count,
                    ),
                    reverse=True,
                )[:baseline_count]
                valid_entries = [comparison_entries[index] for index in winners]
                reviews = [comparison_reviews[index] for index in winners]
                round_diagnostic["comparison"] = {
                    "baseline_count": len(revision_baseline), "compared_count": len(review_entries),
                    "retained_reviewed_count": prior_approved_count,
                    "previous_rejected_reviewed_count": retained_count - prior_approved_count,
                    "retained_demoted_count": demoted_approved_count,
                    "selected_revision_count": sum(index >= len(revision_baseline) for index in winners),
                    "policy": "same_cohort_all_finalists_constraints_approval_score_original_on_tie",
                }
            if reviews is None or len(reviews) != len(valid_entries):
                round_diagnostic["status"] = "review_unavailable"
                review = self._neutral_degraded_review(
                    feedback_parts[-1] if feedback_parts else "批量 Critic 返回不完整"
                )
                for entry in valid_entries:
                    entry["_review_source"] = "neutral_fallback"
                degraded_pool.extend((entry, review) for entry in valid_entries)
                last_review = review
                break

            rejected: list[tuple[dict[str, Any], ReviewResult]] = []
            for entry, review in zip(valid_entries, reviews, strict=True):
                last_review = review
                entry["review"] = review.model_dump(mode="json")
                entry["_review_source"] = (
                    "neutral_fallback" if entry.get("_review_fact_status") == "invalid" else "critic"
                )
                if review.approved:
                    approved.append(entry)
                else:
                    rejected.append((entry, review))
            round_diagnostic.update(status="reviewed", approved_count=len(valid_entries) - len(rejected),
                                    rejected_count=len(rejected))
            known_degraded = {
                tuple(sorted(entry.get("item_ids") or []))
                for entry, _ in degraded_pool
            }
            for entry, review in rejected:
                signature = tuple(sorted(entry.get("item_ids") or []))
                if signature not in known_degraded:
                    degraded_pool.append((entry, review))
                    known_degraded.add(signature)

            if len(approved) >= target:
                break
            if round_index + 1 < MAX_BATCH_ROUNDS:
                missing_actions = [entry for entry, review in rejected
                                   if entry.get("_review_policy_veto")
                                   and entry.get("_review_assessment", {}).get("next_action") == "revise"
                                   and not self._has_revision_directive(entry)]
                if missing_actions:
                    actionable_count = sum(
                        self._has_revision_directive(entry)
                        and entry.get("_review_fact_status") == "verified"
                        and entry.get("_review_assessment", {}).get("next_action") != "gather_evidence"
                        for entry, _ in rejected
                    )
                    slots_needed = max(0, target - len(approved) - actionable_count)
                    repair_targets = self._select_candidate_set(
                        missing_actions, slots_needed,
                        request=str(state.get("request") or ""),
                        evaluation_weights=state.get("evaluation_weights"),
                    ) if slots_needed else []
                    # Reserve directive completion AND generation AND the full
                    # comparison cohort before spending an optional call.
                    while repair_targets and not self.runtime.can_afford_calls(
                        3, agents=(AGENT_CRITIC_BATCH, AGENT_STYLIST_BATCH, AGENT_CRITIC_BATCH),
                        call_scales=(0.4, *self._revision_call_scales(
                            min(target - len(approved), actionable_count + len(repair_targets)),
                            len(valid_entries),
                        )),
                    ):
                        repair_targets.pop()
                    round_diagnostic["directive_repair"] = (
                        BatchOutfitReviewer(self.runtime).repair_directives(state, repair_targets, intent)
                        if repair_targets else {"status": "transaction_budget_skipped" if slots_needed else "not_needed"}
                    )
                    directive_repair_failed = (
                        round_diagnostic["directive_repair"].get("status")
                        == "failed_preserved_original"
                    )
                    for entry in missing_actions:
                        if not self._has_revision_directive(entry):
                            # A directive-less rejection requires an atomic
                            # repair + generation + re-review transaction. If
                            # directive repair itself cannot complete, a full
                            # generic generation + re-review transaction may
                            # still proceed when both calls remain.
                            entry["_directive_repair_status"] = (
                                "blocked" if directive_repair_failed else "generic_regeneration"
                            )
                revision_pool = [
                    entry for entry, _ in rejected
                    if entry.get("_review_fact_status") == "verified"
                    and entry.get("_review_assessment", {}).get("next_action") != "gather_evidence"
                    and entry.get("_directive_repair_status") != "blocked"
                ]
                actionable = [entry for entry in revision_pool if self._has_revision_directive(entry)]
                revision_entries = self._select_candidate_set(
                    actionable,
                    target - len(approved),
                    request=str(state.get("request") or ""),
                    evaluation_weights=state.get("evaluation_weights"),
                )
                if len(revision_entries) < target - len(approved):
                    selected = {tuple(sorted(entry.get("item_ids") or [])) for entry in revision_entries}
                    fallback = [
                        entry for entry in revision_pool
                        if tuple(sorted(entry.get("item_ids") or [])) not in selected
                    ]
                    revision_entries.extend(self._select_candidate_set(
                        fallback,
                        target - len(approved) - len(revision_entries),
                        request=str(state.get("request") or ""),
                        evaluation_weights=state.get("evaluation_weights"),
                    ))
                requested_revision_count = len(revision_entries)
                while revision_entries and not self.runtime.can_afford_calls(
                    2,
                    agents=(AGENT_STYLIST_BATCH, AGENT_CRITIC_BATCH),
                    call_scales=self._revision_call_scales(
                        len(revision_entries), len(valid_entries),
                    ),
                ):
                    revision_entries.pop()
                round_diagnostic["revision_requested_count"] = requested_revision_count
                round_diagnostic["revision_scheduled_count"] = len(revision_entries)
                feedback_parts = tool_failures + [
                    self._revision_feedback(entry, ReviewResult.model_validate(entry["review"]))
                    for entry in revision_entries
                ]
                if not revision_entries:
                    break
                revision_baseline = revision_entries
                continue

        # The bounded loop is terminal. Reuse the best physically valid,
        # constraint-safe rejected candidates instead of discarding them and
        # paying for the complete sequential graph. The status stays honest.
        if len(approved) < target:
            approved_signatures = {
                tuple(sorted(entry.get("item_ids") or [])) for entry in approved
            }
            ranked_degraded = sorted(
                (
                    value for value in degraded_pool
                    if _constraint_safe_degraded_candidate(
                        value[0],
                        allow_unknown_product_evidence=allow_unknown_product_evidence,
                    )
                ),
                key=lambda value: self._candidate_quality(
                    {**value[0], "review": value[1].model_dump(mode="json")},
                    state.get("evaluation_weights"),
                    request=str(state.get("request") or ""),
                ),
                reverse=True,
            )
            for entry, review in ranked_degraded:
                signature = tuple(sorted(entry.get("item_ids") or []))
                if signature in approved_signatures or signature in failed_revision_signatures:
                    continue
                entry["status"] = "DEGRADED_ACCEPTED"
                entry["review"] = review.model_dump(mode="json")
                approved.append(entry)
                approved_signatures.add(signature)

        if len(approved) < target:
            filled = self._deterministic_fill(
                state,
                approved,
                target=target,
                enforce_core_diversity=enforce_core_diversity,
                excluded_signatures=failed_revision_signatures,
            )
            if len(approved) + len(filled) < target and enforce_core_diversity:
                # Strong core diversity is a quality preference, not a reason
                # to discard an otherwise complete bounded batch and rerun the
                # full sequential graph.  Relax it only at terminal recovery.
                filled.extend(
                    self._deterministic_fill(
                        state,
                        [*approved, *filled],
                        target=target,
                        enforce_core_diversity=False,
                        excluded_signatures=failed_revision_signatures,
                    )
                )
            terminal_candidates = deepcopy([*approved, *filled])
            if (
                filled
                and not failed_revision_signatures
                and not any(
                    row.get("status") in {"failed", "invalid_candidate_indices"}
                    for row in self.review_diagnostics
                )
                and self.runtime.can_afford_calls(1, agents=(AGENT_CRITIC_BATCH,))
            ):
                review_start = len(self.review_diagnostics)
                try:
                    fill_reviews = self._review_batch(
                        state, terminal_candidates, intent, phase="terminal_fill", retained=[], previous=[],
                    )
                except Exception as error:  # noqa: BLE001 - deterministic fill remains usable
                    fill_reviews = None
                    self._record_review_failure(review_start, len(filled), error)
                cohorts = {entry.get("_critic_review_cohort") for entry in terminal_candidates}
                if (fill_reviews is not None and len(fill_reviews) == len(terminal_candidates)
                        and len(cohorts) == 1 and None not in cohorts
                        and all(entry.get("_review_fact_status") == "verified" for entry in terminal_candidates)):
                    safe_terminal_candidates: list[dict[str, Any]] = []
                    for entry, review in zip(terminal_candidates, fill_reviews, strict=True):
                        entry["status"] = "STAGED" if review.approved else "DEGRADED_ACCEPTED"
                        entry["review"] = review.model_dump(mode="json")
                        entry["_review_source"] = (
                            "neutral_fallback" if entry.get("_review_fact_status") == "invalid" else "critic"
                        )
                        if review.approved or _constraint_safe_degraded_candidate(
                            entry,
                            allow_unknown_product_evidence=allow_unknown_product_evidence,
                        ):
                            safe_terminal_candidates.append(entry)
                        last_review = review
                    approved = safe_terminal_candidates
                    filled = []
            # Do not rank unreviewed fillers against an existing scored cohort.
            # With no original candidates, neutral degraded recovery remains explicit.
            if not approved:
                approved.extend(filled)

        if not approved:
            return None
        approved = self._select_candidate_set(
            approved,
            target,
            request=str(state.get("request") or ""),
            evaluation_weights=state.get("evaluation_weights"),
        )
        return {
            **state,
            "status": "done",
            "candidates": approved,
            "working_draft": None,
            "user_intent": intent,
            "critic_result": last_review,
            "candidate_retries": max(0, len(trace) - 1),
            "candidate_recovered": False,
            "candidate_recovery_attempted": False,
            "candidate_recovery_issues": [],
            "enough_candidates": len(approved) >= target,
            "handoff_result": AgentHandoffResult(
                status="COMPLETED",
                trace_summary={
                    "agent": AGENT_STYLIST_BATCH,
                    "turns": len(trace),
                    "decisions": [item.get("decision_summary", "") for item in trace],
                },
            ),
            "batch_recommendation": True,
            "batch_rounds": len(trace),
            "batch_core_diversity_enforced": enforce_core_diversity,
            "batch_competitive_slate": competitive_slate,
            "batch_visual_competition": visual_competition,
            "batch_budget_exhausted": bool(self.runtime.budget_exhausted_reason),
            "batch_budget_exhausted_reason": self.runtime.budget_exhausted_reason,
            "batch_runtime_tool_failure_count": max(
                0, int(self.runtime.failed_tool_calls) - runtime_failed_tool_calls_before,
            ),
            "batch_tool_failures_recovered": bool(
                int(self.runtime.failed_tool_calls) - runtime_failed_tool_calls_before > 0
                and approved
            ),
            "batch_review_diagnostics": list(self.review_diagnostics),
            "batch_generation_contexts": generation_contexts,
            "batch_round_diagnostics": round_diagnostics,
        }

    def _expanded_candidate_facts(
        self, state: dict[str, Any], reviewed: list[dict[str, Any]] | None = None,
    ) -> Any:
        """Expose bounded wardrobe alternatives without new retrieval/model calls."""
        from styleforge.models.agentic_contract import EnvironmentFacts

        facts = state.get("environment_facts") or EnvironmentFacts()
        constraints = state.get("semantic_item_constraints") or []
        eligible_items = [
            item
            for item in self.environment.wardrobe_items
            if item_satisfies_constraints(item, constraints)
        ]
        by_slot, _ = self._candidate_core_pool(
            str(state.get("request") or ""),
            source_items=eligible_items,
            fit_goals=state.get("semantic_fit_goals") or [],
        )
        original = [item for item in facts.request_candidates
                    if item_satisfies_constraints(item, constraints)]
        pinned_ids = list(dict.fromkeys(
            item_id for entry in reviewed or [] for item_id in entry.get("item_ids") or []
        ))
        if facts.selected_item is not None:
            pinned_ids.insert(0, facts.selected_item.item_id)
        pinned_ids = list(dict.fromkeys(pinned_ids))
        evidence_selection = select_product_evidence_candidates(
            items=eligible_items,
            fit_goals=state.get("semantic_fit_goals") or [],
            relevance_scores=getattr(self.environment, "request_relevance_scores", {}),
            per_goal_limit=2,
            total_limit=8,
        )
        revision_ids = list(dict.fromkeys(
            item_id
            for target in (state.get("batch_revision_retrieval") or {}).get("targets", [])
            for replacement in target.get("replacements") or []
            for item_id in replacement.get("candidate_item_ids") or []
            if item_id not in pinned_ids
        ))[:12]
        evidence_ids = [
            item_id for item_id in evidence_selection.item_ids
            if item_id not in pinned_ids and item_id not in revision_ids
        ]
        capability_ranked = any(
            str(
                goal.get("capability", "other")
                if isinstance(goal, dict)
                else getattr(goal, "capability", "other")
            ) not in {"", "other"}
            for goal in state.get("semantic_fit_goals") or []
        )
        # Preserve current/reviewed facts first, but reserve context positions
        # for every bounded evidence candidate before per-slot expansion.
        # A revision context must keep the baseline and the newly retrieved
        # alternatives visible together. Product-evidence pins fill the
        # remaining reserved space; ordinary per-slot expansion follows.
        ordered = list(pinned_ids[:15])
        for item_id in [*revision_ids, *evidence_ids]:
            if len(ordered) >= MAX_BATCH_CONTEXT_ITEMS:
                break
            if item_id not in ordered:
                ordered.append(item_id)
        # Reserve actual alternatives for each available slot, not a dump of
        # the entire wardrobe. The original semantic/keyword slate is retained.
        quotas = {"top": 5, "bottom": 5, "one_piece": 4, "footwear": 5, "bag": 3, "accessory": 6, "outerwear": 4}
        required = [slot for slot in dict.fromkeys(state.get("semantic_required_slots") or []) if slot in quotas]
        primary = list(required)
        choice_slots = list(dict.fromkeys(slot for choice in state.get("semantic_slot_choices") or []
                                          for slot in choice["slots"] if slot in quotas))
        if required:
            if "one_piece" in required and not {"top", "bottom"} & set(required):
                primary = list(dict.fromkeys([*required, "footwear"]))
            elif {"top", "bottom"} & set(required) and "one_piece" not in required:
                primary = list(dict.fromkeys([*required, "top", "bottom", "footwear"]))
            else:
                primary = list(dict.fromkeys([*required, "top", "bottom", "one_piece", "footwear"]))
            # Reserve most of the context for the LLM-resolved structure while
            # leaving room for optional styling, without interpreting raw text.
            for slot in primary:
                quotas[slot] = max(quotas[slot], min(12, 24 // len(primary)))
            while sum(quotas[slot] for slot in primary) < 24:
                slot = min(primary, key=lambda value: quotas[value])
                quotas[slot] += 1
        # Expose every OR option without turning it into a mandatory slot.
        secondary = [*choice_slots, *(["outerwear", "bag", "accessory", *quotas] if primary else list(quotas))]
        slot_order = list(dict.fromkeys([*primary, *secondary]))
        available_by_slot = {
            slot: len({item.item_id for item in [*original, *by_slot.get(slot, [])]
                       if infer_slot(item.item_type) == slot})
            for slot in quotas
        }
        for slot in slot_order:
            quota = quotas.get(slot, 0)
            visible = sum(
                infer_slot(str(item.item_type)) == slot
                for item in self.environment.wardrobe_items_for(ordered)
            )
            original_slot = [item for item in original if infer_slot(item.item_type) == slot]
            if capability_ranked:
                # ``by_slot`` already combines semantic capability suitability,
                # product evidence and request relevance. Do not overwrite that
                # ordering with approximate similarity at the final boundary.
                pool = [*by_slot.get(slot, []), *original_slot]
            else:
                # Preserve the established shortlist-first contract for tasks
                # without an LLM-selected capability objective.
                pool = [*original_slot, *by_slot.get(slot, [])]
                relevance = getattr(self.environment, "request_relevance_scores", {})
                if relevance:
                    pool.sort(key=lambda item: -relevance.get(item.item_id, -1.0))
            pool = list({item.item_id: item for item in pool}.values())[:max(4, quota * 2)]
            for item in diverse_items(pool, quota):
                if visible >= quota or len(ordered) >= MAX_BATCH_CONTEXT_ITEMS:
                    break
                if item.item_id not in ordered:
                    ordered.append(item.item_id)
                    visible += 1
        # Reuse spare category quotas in sparse wardrobes rather than losing
        # previously visible alternatives when only a few slots exist.
        remaining = [*original, *[item for items in by_slot.values() for item in items]]
        for item in diverse_items(remaining, len(remaining)):
            if len(ordered) >= MAX_BATCH_CONTEXT_ITEMS:
                break
            if item.item_id not in ordered:
                ordered.append(item.item_id)
        ordered = ordered[:MAX_BATCH_CONTEXT_ITEMS]
        ordered = [item.item_id for item in self.environment.wardrobe_items_for(ordered)
                   if item_satisfies_constraints(item, constraints)]
        # Reuse the authoritative snapshot projection (including color source)
        # rather than hand-creating a second catalog-to-prompt conversion.
        snapshots = self.environment.snapshot_outfit("batch-context", ordered).items
        state["batch_context_slot_coverage"] = {
            "primary_slots": primary,
            "eligible_count_by_slot": available_by_slot,
            "visible_count_by_slot": {
                slot: sum(infer_slot(item.item_type) == slot for item in snapshots) for slot in quotas
            },
            "quota_by_slot": quotas,
            "scope": "constraint_eligible_semantic_capability_ranked_inventory",
        }
        state["batch_context_product_evidence"] = ProductEvidenceRuntimeContext(
            groups=evidence_selection.groups,
            pinned_item_ids=evidence_selection.item_ids,
            visible_item_ids=tuple(
                item_id for item_id in evidence_selection.item_ids if item_id in ordered
            ),
            unresolved_requirement_ids=evidence_selection.unresolved_requirement_ids,
        ).model_dump(mode="json")
        return facts.model_copy(update={"request_candidates": snapshots})

    @staticmethod
    def _revision_feedback(entry: dict[str, Any], review: ReviewResult) -> str:
        item_ids = ",".join(str(value) for value in entry.get("item_ids") or [])
        issue = review.feedback or "；".join(review.issues) or "候选未通过审校"
        directive = review.revision_directive
        if directive and directive.replace_slots:
            replacements = "；".join(
                f"{slot}→{directive.replacement_goals[index] if index < len(directive.replacement_goals) else '修复该槽位问题'}"
                for index, slot in enumerate(directive.replace_slots)
            )
            preserve = "、".join(directive.preserve_slots) or "其余类别"
            return (
                f"待修订单品集合[{item_ids}]：{issue}。原样保留[{preserve}]；"
                f"仅替换[{replacements}]；不得原样重复该集合。"
            )
        return f"待修订单品集合[{item_ids}]：{issue}。保留合适单品，仅修订问题部分；不得原样重复该集合。"

    @staticmethod
    def _has_revision_directive(entry: dict[str, Any]) -> bool:
        review = ReviewResult.model_validate(entry.get("review") or {"approved": False})
        return bool(review.revision_directive and review.revision_directive.replace_slots)

    def _validation_feedback(self, state: dict[str, Any], draft: Any, issues: list[str]) -> dict[str, Any]:
        """Expose validator category bindings without reparsing natural language."""
        by_slot: dict[str, list[str]] = {}
        for item in draft.outfit.items:
            by_slot.setdefault(infer_slot(str(item.item_type)), []).append(item.item_id)
        missing = missing_required_slots(draft.outfit.items, state.get("semantic_required_slots") or [])
        options: dict[str, list[str]] = {slot: [] for slot in missing}
        facts = state.get("environment_facts")
        for item in getattr(facts, "request_candidates", []):
            slot = infer_slot(str(item.item_type))
            if slot in options and item_satisfies_constraints(item, state.get("semantic_item_constraints")):
                options[slot].append(item.item_id)
        return {
            "item_ids": list(draft.outfit.item_ids), "issues": list(issues),
            "item_ids_by_slot": by_slot, "missing_required_slots": missing,
            "visible_options_by_missing_slot": options,
        }

    def _repair_invalid_candidates(
        self, state: dict[str, Any], round_state: dict[str, Any],
        invalid: list[dict[str, Any]], accepted: list[dict[str, Any]],
        generation_count: int, seen: set, seen_core: set, trace: list,
        *, enforce_core_diversity: bool,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Give the generator one bounded, validated repair before recovery."""
        targets = invalid[:max(0, generation_count - len(accepted))]
        diagnostic: dict[str, Any] = {
            "requested_count": len(targets), "scheduled_count": 0,
            "repaired_count": 0, "invalid_candidates": [], "tool_failures": [],
        }
        # Keep enough time and calls for the mandatory first Critic review.
        while targets and not self.runtime.can_afford_calls(
            2, agents=(AGENT_STYLIST_BATCH, AGENT_CRITIC_BATCH),
            call_scales=(len(targets) / max(1, generation_count), 1.0),
        ):
            targets = targets[:-1]
        if not targets:
            diagnostic["status"] = "transaction_budget_skipped"
            return [], diagnostic
        repair_state = {
            **round_state, "batch_drafts": [], "working_draft": state.get("base_draft"),
            "candidates": list(accepted), "gate_feedback": None,
            "batch_revision_context": {
                "phase": "validation_repair", "targets": deepcopy(targets),
                "accepted_item_sets": [entry["item_ids"] for entry in accepted],
            },
            "goal": f"本轮只修复指定的 {len(targets)} 套候选；按序提交完整搭配，保持原有合理设计并纠正环境校验错误。",
        }
        diagnostic["scheduled_count"] = len(targets)
        try:
            call = self.runtime.call(
                AGENT_STYLIST_BATCH, repair_state, decision_model=StylistDecision,
                allow_protocol_retry=False,
            )
        except ContextLimitError:
            diagnostic["status"] = "context_limit_preserved_valid"
            return [], diagnostic
        trace.append(call.trace)
        if call.protocol_error is not None:
            diagnostic["status"] = "protocol_error_preserved_valid"
            return [], diagnostic
        diagnostic["tool_call_count"] = len(call.tool_uses)
        for tool_use in call.tool_uses[:len(targets)]:
            result = self.runtime.execute_tool(tool_use.name, tool_use.arguments, state=repair_state)
            if result.status != "ok":
                diagnostic["tool_failures"].append(result.observation)
                continue
            repair_state.update(result.state_updates or {})
        repaired = []
        for draft in repair_state.get("batch_drafts") or []:
            issues = self._validation_issues(
                state, draft, seen, seen_core,
                enforce_core_diversity=enforce_core_diversity,
            )
            if issues:
                diagnostic["invalid_candidates"].append(self._validation_feedback(state, draft, issues))
                continue
            seen.add(tuple(sorted(draft.outfit.item_ids)))
            seen_core.add(self._core_signature(draft.outfit.items))
            repaired.append({
                "status": "STAGED", "run_id": state.get("run_id", ""),
                "outfit": draft.outfit, "item_ids": list(draft.outfit.item_ids),
                "environment_valid": True,
            })
        diagnostic.update(
            status="completed" if len(repaired) == len(targets) else "incomplete_preserved_valid",
            repaired_count=len(repaired),
        )
        return repaired, diagnostic

    @staticmethod
    def _revision_call_scales(revision_count: int, reviewed_count: int) -> tuple[float, float]:
        cohort = max(1, reviewed_count)
        return (
            revision_count / cohort,
            (cohort + revision_count) / cohort,
        )

    @staticmethod
    def _value(source: Any, key: str, default: Any = "") -> Any:
        return source.get(key, default) if isinstance(source, dict) else getattr(source, key, default)

    def _retrieve_revision_alternatives(
        self,
        state: dict[str, Any],
        entries: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Batch-retrieve slot-scoped alternatives for Critic repair goals."""

        constraints = state.get("semantic_item_constraints") or []
        fit_goals = state.get("semantic_fit_goals") or []
        request = " ".join(str(state.get("request") or "").split())[:240]
        targets = [self._revision_target(entry) for entry in entries]
        queries: list[str] = []
        groups: list[list[Any]] = []
        bindings: list[tuple[int, int]] = []
        evidence_filters: list[dict[str, Any]] = []
        for target_index, (entry, target) in enumerate(zip(entries, targets, strict=True)):
            outfit = entry.get("outfit")
            items = list(getattr(outfit, "items", None) or [])
            preserved_ids = {
                item_id
                for item_ids in target.get("preserve_item_ids_by_slot", {}).values()
                for item_id in item_ids
            }
            anchors = [item for item in items if item.item_id in preserved_ids]
            anchor_text = " ".join(
                " ".join(str(value or "") for value in (item.name, item.item_type, item.color))
                for item in anchors
            )[:280]
            for replacement_index, replacement in enumerate(target.get("replacements") or []):
                slot = str(replacement.get("slot") or "")
                if not slot:
                    continue
                old_ids = {
                    item.item_id for item in items
                    if infer_slot(str(item.item_type)) == slot
                }
                group = [
                    item for item in self.environment.wardrobe_items
                    if infer_slot(str(item.item_type)) == slot
                    and item.item_id not in old_ids
                    and item_satisfies_constraints(item, constraints)
                ]
                slot_fit_goals = [
                    fit_goal for fit_goal in fit_goals
                    if str(self._value(fit_goal, "slot", "")) in {slot, "outfit"}
                    and str(self._value(fit_goal, "priority", "required")) == "required"
                    and str(self._value(fit_goal, "evidence_basis", "visible_assessment"))
                    == "product_verification"
                ]
                before_evidence_filter = len(group)
                required_evidence_ids: set[str] | None = None
                requirement_ids: list[str] = []
                if slot_fit_goals:
                    evidence_selection = select_product_evidence_candidates(
                        items=group,
                        fit_goals=slot_fit_goals,
                        relevance_scores=getattr(self.environment, "request_relevance_scores", {}),
                        per_goal_limit=max(1, len(group)),
                        total_limit=max(1, len(group)),
                    )
                    for evidence_group in evidence_selection.groups:
                        requirement_ids.append(evidence_group.requirement_id)
                        supported_ids = set(evidence_group.item_ids)
                        required_evidence_ids = (
                            supported_ids if required_evidence_ids is None
                            else required_evidence_ids & supported_ids
                        )
                    group = [
                        item for item in group
                        if str(item.item_id) in (required_evidence_ids or set())
                    ]
                evidence_filters.append({
                    "target_index": target_index + 1,
                    "slot": slot,
                    "required_product_goal_count": len(slot_fit_goals),
                    "requirement_ids": requirement_ids,
                    "candidate_count_before": before_evidence_filter,
                    "qualified_count": len(group),
                })
                if not group:
                    continue
                goal_terms: list[str] = []
                for fit_goal in fit_goals:
                    if str(self._value(fit_goal, "slot", "")) != slot:
                        continue
                    goal_terms.extend([
                        str(self._value(fit_goal, "source_text", "")),
                        str(self._value(fit_goal, "goal", "")),
                        *product_verification_terms(fit_goal),
                    ])
                query = " ".join(dict.fromkeys(
                    part.strip()
                    for part in [
                        request,
                        str(replacement.get("goal") or ""),
                        slot,
                        *goal_terms,
                        f"compatible with {anchor_text}" if anchor_text else "",
                    ]
                    if part and part.strip()
                ))[:500]
                queries.append(query)
                groups.append(group)
                bindings.append((target_index, replacement_index))

        outcomes = self.environment.search_wardrobe_many(queries, groups, limit=3) if queries else []
        priority_ids: list[str] = []
        retrieval_rows: list[dict[str, Any]] = []
        for query, outcome, (target_index, replacement_index) in zip(
            queries, outcomes, bindings, strict=True,
        ):
            item_ids = [item.item_id for item in outcome.results]
            targets[target_index]["replacements"][replacement_index]["candidate_item_ids"] = item_ids
            for item_id in item_ids:
                if item_id not in priority_ids and len(priority_ids) < 12:
                    priority_ids.append(item_id)
            retrieval_rows.append({
                "target_index": target_index + 1,
                "slot": targets[target_index]["replacements"][replacement_index]["slot"],
                "query": query,
                "item_ids": item_ids,
                "mode": outcome.retrieval_mode,
                "semantic_available": outcome.semantic_available,
            })
        return {
            "query_count": len(queries),
            "retrieved_item_count": len(priority_ids),
            "retrieved_item_ids": priority_ids,
            "targets": targets,
            "searches": retrieval_rows,
            "evidence_filters": evidence_filters,
        }

    @staticmethod
    def _revision_target(entry: dict[str, Any]) -> dict[str, Any]:
        review = ReviewResult.model_validate(entry.get("review") or {"approved": False})
        directive = review.revision_directive
        outfit = entry.get("outfit")
        items = list(getattr(outfit, "items", None) or [])
        replace_slots = list(dict.fromkeys(directive.replace_slots if directive else []))
        present_slots = list(dict.fromkeys(infer_slot(str(item.item_type)) for item in items))
        preserve_slots = list(dict.fromkeys(directive.preserve_slots if directive else []))
        preserve_slots = [
            slot for slot in [*preserve_slots, *present_slots]
            if slot in present_slots and slot not in replace_slots
        ]
        preserve_slots = list(dict.fromkeys(preserve_slots))
        preserve_by_slot = {
            slot: [item.item_id for item in items if infer_slot(str(item.item_type)) == slot]
            for slot in preserve_slots
        }
        goals = list(directive.replacement_goals if directive else [])
        return {
            "item_ids": list(entry.get("item_ids") or []),
            "preserve_item_ids_by_slot": preserve_by_slot,
            "replacements": [
                {"slot": slot, "goal": goals[index] if index < len(goals) else ""}
                for index, slot in enumerate(replace_slots)
            ],
        }

    @classmethod
    def _revision_contract_issues(cls, baseline: dict[str, Any], outfit: Any) -> list[str]:
        target = cls._revision_target(baseline)
        if not target["replacements"]:
            return []
        revised_items = list(getattr(outfit, "items", None) or [])
        revised_ids = {item.item_id for item in revised_items}
        issues: list[str] = []
        for slot, item_ids in target["preserve_item_ids_by_slot"].items():
            missing = [item_id for item_id in item_ids if item_id not in revised_ids]
            if missing:
                issues.append(f"定向修订未原样保留 {slot}：{','.join(missing)}")
        baseline_outfit = baseline.get("outfit")
        baseline_items = list(getattr(baseline_outfit, "items", None) or [])
        for row in target["replacements"]:
            slot = row["slot"]
            old_ids = {item.item_id for item in baseline_items if infer_slot(str(item.item_type)) == slot}
            new_ids = {item.item_id for item in revised_items if infer_slot(str(item.item_type)) == slot}
            if not new_ids or new_ids == old_ids:
                issues.append(f"定向修订没有替换 {slot}")
        return issues

    _neutral_degraded_review = staticmethod(BatchOutfitReviewer._neutral_degraded_review)

    def _has_visual_facts(self) -> bool:
        """Whether this wardrobe carries usable persisted visual enrichment."""

        return any(
            float(getattr(item, "attribute_confidence", 0.0) or 0.0) >= 0.70
            and bool(getattr(item, "attributes", None))
            for item in self.environment.wardrobe_items
        )

    @staticmethod
    def _candidate_quality(
        entry: dict[str, Any],
        evaluation_weights: dict[str, Any] | None = None,
        *,
        request: str = "",
    ) -> float:
        score = score_harness_candidate(entry, evaluation_weights)
        return float(calibrate_context_score(request, entry, score)["score"]) / 10.0

    @staticmethod
    def _candidate_grounding(entry: dict[str, Any]) -> float:
        outfit = entry.get("outfit")
        items = list(getattr(outfit, "items", None) or [])
        if not items:
            return 0.0
        grounded = 0.0
        for item in items:
            color = str(getattr(item, "color", "") or "").strip().lower()
            if color not in {"", "unknown", "未知", "unspecified"}:
                grounded += 0.5
            if getattr(item, "features", None):
                grounded += 0.5
        return grounded / len(items)

    @staticmethod
    def _candidate_travel_utility(entry: dict[str, Any]) -> float:
        outfit = entry.get("outfit")
        items = list(getattr(outfit, "items", None) or [])
        return float(
            sum(positive - risk for positive, risk in map(_walking_item_signal, items))
        )

    @staticmethod
    def _candidate_formal_utility(entry: dict[str, Any]) -> float:
        outfit = entry.get("outfit")
        items = list(getattr(outfit, "items", None) or [])
        utility = 0.0
        for item in items:
            text = " ".join((
                _item_text(item),
                str(getattr(item, "visual_description", "") or "").lower(),
            ))
            utility += sum(marker in text for marker in _FORMAL_POSITIVE_MARKERS)
            risk = sum(marker in text for marker in _FORMAL_RISK_MARKERS)
            if infer_slot(str(getattr(item, "item_type", ""))) in {
                "top", "bottom", "one_piece", "footwear",
            }:
                risk *= 2
            utility -= risk
        return utility

    @classmethod
    def _select_candidate_set(
        cls,
        entries: list[dict[str, Any]],
        target: int,
        request: str = "",
        evaluation_weights: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Select a quality-first slate, then reward useful cross-outfit diversity."""

        selected: list[dict[str, Any]] = []
        remaining = list(entries)
        walking_travel = _is_walking_travel_request(request)
        formal_event = _is_formal_event_request(request)
        # Relative preferences are only comparable inside one review call.
        cohorts = {entry.get("_critic_review_cohort") for entry in entries}
        use_preference = len(cohorts) == 1 and None not in cohorts and all(
            entry.get("_critic_preference_rank") for entry in entries
        )
        while remaining and len(selected) < target:
            def selection_key(entry: dict[str, Any]) -> tuple[float, ...]:
                review = entry.get("review") or {}
                approved = int(
                    bool(review.get("approved"))
                    and str(entry.get("status")) != "DEGRADED_ACCEPTED"
                )
                quality = cls._candidate_quality(entry, evaluation_weights, request=request)
                grounding = cls._candidate_grounding(entry)
                travel_utility = (
                    cls._candidate_travel_utility(entry) if walking_travel else 0.0
                )
                formal_utility = (
                    cls._candidate_formal_utility(entry) if formal_event else 0.0
                )
                diversity = 0.0
                reuse = 0.0
                if selected:
                    current = set(cls._core_signature(entry["outfit"].items))
                    similarities = []
                    for chosen in selected:
                        previous = set(cls._core_signature(chosen["outfit"].items))
                        similarities.append(
                            len(current & previous) / max(1, len(current | previous))
                        )
                    diversity = 1.0 - max(similarities, default=0.0)
                    if walking_travel:
                        reusable = {
                            str(item.item_id)
                            for item in entry["outfit"].items
                            if infer_slot(str(item.item_type)) in {"footwear", "bag"}
                        }
                        reuse = float(
                            any(
                                reusable
                                & {
                                    str(item.item_id)
                                    for item in chosen["outfit"].items
                                    if infer_slot(str(item.item_type))
                                    in {"footwear", "bag"}
                                }
                                for chosen in selected
                            )
                        )
                secondary = (
                    (0.75 * diversity)
                    + (0.15 * grounding)
                    + (0.35 * travel_utility)
                    + (0.4 * reuse)
                )
                return (
                    float(approved),
                    quality,
                    formal_utility,
                    -float(entry["_critic_preference_rank"]) if use_preference else 0.0,
                    secondary,
                    travel_utility,
                    reuse,
                    diversity,
                    grounding,
                    float(bool(entry.get("_grounded_fill"))),
                )

            chosen = max(remaining, key=selection_key)
            selected.append(chosen)
            remaining.remove(chosen)
        return selected

    def _deterministic_fill(
        self,
        state: dict[str, Any],
        existing: list[dict[str, Any]],
        *,
        target: int,
        enforce_core_diversity: bool,
        excluded_signatures: set[tuple[str, ...]] | None = None,
    ) -> list[dict[str, Any]]:
        """Fill a bounded Agent slate from safe grounded cores without more LLM calls."""
        if len(existing) >= target:
            return []
        request = str(state.get("request") or "")
        desired = desired_features_for_request(request)
        by_slot, cores = self._candidate_core_pool(
            request, [item for item in self.environment.wardrobe_items
                      if item_satisfies_constraints(item, state.get("semantic_item_constraints"))],
            fit_goals=state.get("semantic_fit_goals") or [],
        )
        required_slots = state.get("semantic_required_slots") or []
        if any(not by_slot.get(slot) for slot in required_slots):
            return []
        choices = state.get("semantic_slot_choices") or []
        if slot_choice_issues({slot for slot, items in by_slot.items() if items}, choices):
            return []

        outerwear = by_slot.get("outerwear", [])
        travel_bags = by_slot.get("bag", [])
        walking_travel = _is_walking_context(
            request,
            state.get("semantic_fit_goals") or [],
        )
        needs_outerwear = bool(
            {"warm", "waterproof", "windproof"} & desired
            or any(marker in request.lower() for marker in ("外层", "外套", "coat", "outerwear"))
        )
        seen = {
            *{tuple(sorted(entry.get("item_ids") or [])) for entry in existing},
            *(excluded_signatures or set()),
        }
        seen_core = {
            self._core_signature(entry["outfit"].items)
            for entry in existing
            if entry.get("outfit") is not None
        }
        base_draft = state.get("base_draft")
        if base_draft is None:
            return []

        filled: list[dict[str, Any]] = []
        neutral_scores = ReviewDimensionScores(
            request_relevance=5,
            request_specificity=5,
            outfit_coordination=5,
            wearability=5,
            freshness=5,
        )
        required_core = [slot for slot in required_slots if slot in {"top", "bottom", "one_piece", "footwear"}]
        remaining_cores = [core for core in cores if not missing_required_slots(core, required_core)]
        if not enforce_core_diversity:
            # Review actual optional-item variants of a strong core before
            # forcing a worse core. Each resulting full item set is validated.
            # Compare different ranked cores before spending the bounded pool
            # on several accessories attached to the same core. Reuse remains
            # available after the first pass, and capsules retain quality-first
            # core variants rather than forced novelty.
            if walking_travel:
                remaining_cores = [core for core in remaining_cores for _ in range(min(target, 3))]
            else:
                remaining_cores = remaining_cores * min(target, 3)
        variant_by_core: dict[tuple[str, ...], int] = {}
        while remaining_cores:
            if seen_core and enforce_core_diversity:
                core = max(
                    remaining_cores,
                    key=lambda value: (
                        min(
                            len({str(item.item_id) for item in value} - set(signature))
                            / len(value)
                            for signature in seen_core
                        ),
                        # max() preserves the first item on ties, retaining
                        # quality order without a quadratic list.index scan.
                    ),
                )
            else:
                core = remaining_cores[0]
            remaining_cores.remove(core)
            core_key = tuple(str(item.item_id) for item in core)
            variant = variant_by_core.get(core_key, 0)
            variant_by_core[core_key] = variant + 1
            support_variant = variant if walking_travel else len(existing) + len(filled)
            selected = list(core)
            # Core alternatives cannot be concatenated (dress + separates).
            if needs_outerwear and outerwear:
                selected.append(outerwear[variant % len(outerwear)])
            if walking_travel and travel_bags and variant % 2 == 0:
                # Optional support items yield distinct full-set variants when
                # the only safe rain core must be reused. Required bags are
                # still restored by the required-slot pass below.
                selected.append(travel_bags[(variant // 2) % len(travel_bags)])
            for slot in missing_required_slots(selected, required_slots):
                selected.append(by_slot[slot][support_variant % len(by_slot[slot])])
            for choice in choices:
                present = {infer_slot(item.item_type) for item in selected}
                if present.intersection(choice["slots"]):
                    continue
                options = [slot for slot in choice["slots"] if by_slot.get(slot)
                           and (slot not in {"top", "bottom", "one_piece", "footwear"}
                                or (slot == "one_piece" and not present.intersection({"top", "bottom"}))
                                or (slot in {"top", "bottom"} and "one_piece" not in present))]
                if not options:
                    break
                slot = options[support_variant % len(options)]
                selected.append(by_slot[slot][support_variant % len(by_slot[slot])])
            plan = ModifyPlan(
                ops=[ModifyOp(action="add", item_id=item.item_id) for item in selected],
                reasoning="Agent 批量轮次后由衣柜事实补足的安全候选。",
            )
            draft, issues = self.environment.modify_outfit(base_draft, plan)
            if issues or draft is None:
                continue
            validation = self._validation_issues(
                state,
                draft,
                seen,
                seen_core,
                enforce_core_diversity=enforce_core_diversity,
            )
            if validation:
                continue
            signature = tuple(sorted(draft.outfit.item_ids))
            seen.add(signature)
            seen_core.add(self._core_signature(draft.outfit.items))
            review = ReviewResult(
                approved=False,
                issues=["批量 Agent 未生成足够候选，使用确定性安全补位"],
                feedback="建议用户结合场景再次确认该降级候选。",
                dimension_scores=neutral_scores,
            )
            filled.append(
                {
                    "status": "DEGRADED_ACCEPTED",
                    "run_id": state.get("run_id", ""),
                    "outfit": draft.outfit,
                    "item_ids": list(draft.outfit.item_ids),
                    "environment_valid": True,
                    "_grounded_fill": True,
                    "_review_source": "neutral_fallback",
                    "review": review.model_dump(mode="json"),
                }
            )
            if len(existing) + len(filled) >= target:
                break
        return filled

    def _candidate_core_pool(
        self,
        request: str,
        source_items: list[Any] | None = None,
        fit_goals: list[Any] | tuple[Any, ...] | None = None,
    ) -> tuple[dict[str, list[Any]], list[list[Any]]]:
        """Build one ranked, constraint-safe core pool for prompts and recovery."""
        source_key = (
            tuple(str(item.item_id) for item in source_items)
            if source_items is not None
            else None
        )
        goal_payloads = [
            goal if isinstance(goal, dict) else goal.model_dump(mode="json")
            for goal in fit_goals or ()
        ]
        goal_key = tuple(sorted(
            str(value)
            for goal in goal_payloads
            for value in (
                goal.get("slot", ""),
                goal.get("source_text", ""),
                goal.get("goal", ""),
                goal.get("priority", ""),
                goal.get("evidence_basis", ""),
                goal.get("capability", ""),
                *(goal.get("verification_terms", []) or []),
            )
            if value
        ))
        cache_key = (request, source_key, goal_key)
        cached = self._candidate_pool_cache.get(cache_key)
        if cached is not None:
            return cached
        desired = desired_features_for_request(request)
        professional = is_professional_request(request)
        by_slot: dict[str, list[Any]] = {}
        for item in (source_items if source_items is not None else list(self.environment.wardrobe_items)):
            if not _item_allowed_for_batch(request, item):
                continue
            by_slot.setdefault(infer_slot(str(item.item_type)), []).append(item)

        rainy = is_rain_request(request)
        walking_travel = _is_walking_context(request, fit_goals)
        cold_scene = semantic_capability_covers_feature("warm", fit_goals)
        evidence_by_id = {
            str(item.item_id): item_feature_evidence(item)
            for items in by_slot.values()
            for item in items
        }
        evidence_selection = select_product_evidence_candidates(
            items=[item for items in by_slot.values() for item in items],
            fit_goals=fit_goals,
            relevance_scores=getattr(self.environment, "request_relevance_scores", {}),
            per_goal_limit=2,
            total_limit=8,
        )
        evidence_goal_count: dict[str, int] = {}
        for group in evidence_selection.groups:
            for item_id in group.item_ids:
                evidence_goal_count[item_id] = evidence_goal_count.get(item_id, 0) + 1

        def context_score(item: Any, evidence: set[str]) -> int:
            score = 0
            if walking_travel:
                positive, travel_risk = _walking_item_signal(item, evidence)
                conflict = professional_item_signal(item)[1]
                occasion_mismatch = len({"formal", "wedding", "party", "date"} & evidence)
                score += (
                    (positive * 2)
                    - (travel_risk * 3)
                    - (conflict * 3)
                    - (occasion_mismatch * 2)
                    - int("high_heels" in evidence) * 3
                )
            if cold_scene:
                cold_positive, cold_risk = _cold_scene_item_signal(item, evidence)
                score += (cold_positive * 3) - (cold_risk * 5)
            return score

        def grounding_score(item: Any, evidence: set[str]) -> int:
            color = str(getattr(item, "color", "") or "").strip().lower()
            known_color = color not in {"", "unknown", "未知", "unspecified"}
            return int(known_color) + min(3, len(evidence))

        def desired_score(item: Any, evidence: set[str]) -> int:
            matched = set(desired & evidence)
            if infer_slot(str(item.item_type)) != "footwear":
                matched -= {"comfortable", "cushioned", "non_slip"}
            return len(matched)

        rank_by_id: dict[str, tuple[int, int, int, int, int, int]] = {}

        def rank_components(item: Any) -> tuple[int, int, int, int, int, int]:
            item_id = str(item.item_id)
            cached_rank = rank_by_id.get(item_id)
            if cached_rank is not None:
                return cached_rank
            evidence = evidence_by_id[item_id]
            positive = professional_item_signal(item)[0] if professional else 0
            style_risk = professional_style_risk(item) if professional else 0
            risk = rain_item_risk(item) if rainy else 0
            result = (
                risk,
                style_risk,
                desired_score(item, evidence),
                context_score(item, evidence),
                positive,
                grounding_score(item, evidence),
            )
            rank_by_id[item_id] = result
            return result

        def item_rank(item: Any) -> tuple[int, int, int, float, int, int, int, int, str]:
            risk, style_risk, desired_value, context_value, positive, grounding = (
                rank_components(item)
            )
            return (
                -risk,
                -style_risk,
                evidence_goal_count.get(str(item.item_id), 0),
                context_value,
                getattr(self.environment, "request_relevance_scores", {}).get(item.item_id, 0.0),
                desired_value,
                positive,
                grounding,
                str(item.item_id),
            )

        for items in by_slot.values():
            items.sort(key=item_rank, reverse=True)

        footwear = by_slot.get("footwear", [])[:12]
        cores: list[list[Any]] = [
            [one_piece, shoe]
            for one_piece, shoe in product(by_slot.get("one_piece", [])[:12], footwear)
        ]
        cores.extend(
            [top, bottom, shoe]
            for top, bottom, shoe in product(
                by_slot.get("top", [])[:12],
                by_slot.get("bottom", [])[:12],
                footwear,
            )
        )
        cores.sort(
            key=lambda items: (
                -sum(rank_components(item)[0] for item in items),
                -sum(rank_components(item)[1] for item in items),
                sum(evidence_goal_count.get(str(item.item_id), 0) for item in items),
                sum(rank_components(item)[3] for item in items),
                sum(getattr(self.environment, "request_relevance_scores", {}).get(item.item_id, 0.0)
                    for item in items),
                sum(rank_components(item)[2] for item in items),
                sum(rank_components(item)[4] for item in items),
                sum(rank_components(item)[5] for item in items),
                tuple(str(item.item_id) for item in items),
            ),
            reverse=True,
        )
        result = (by_slot, cores)
        self._candidate_pool_cache[cache_key] = result
        return result

    def _diverse_core_blueprints(
        self,
        state: dict[str, Any],
        target: int,
    ) -> list[list[str]]:
        """Offer ranked grounded references without forcing core differences."""
        facts = state.get("environment_facts")
        prefetched = list(getattr(facts, "request_candidates", None) or [])
        _, cores = self._candidate_core_pool(
            str(state.get("request") or ""),
            prefetched or None,
            fit_goals=state.get("semantic_fit_goals") or [],
        )
        selected = cores[:target]
        return [[str(item.item_id) for item in core] for core in selected]

    @staticmethod
    def _select_diverse_cores(
        cores: list[list[Any]],
        target: int,
    ) -> list[list[Any]]:
        """Greedily select grounded cores with the least repeated items."""
        selected: list[list[Any]] = []
        used_ids: set[str] = set()
        remaining = list(cores)
        while remaining and len(selected) < target:
            if not selected:
                best = remaining[0]
            else:
                best = max(
                    remaining,
                    key=lambda core: (
                        sum(str(item.item_id) not in used_ids for item in core)
                        / len(core),
                        -max(
                            len(
                                {str(item.item_id) for item in core}
                                & {str(item.item_id) for item in chosen}
                            )
                            for chosen in selected
                        ),
                        # max() already keeps the first equally ranked core.
                    ),
                )
            selected.append(best)
            used_ids.update(str(item.item_id) for item in best)
            remaining.remove(best)
        return selected

    @staticmethod
    def _blueprints_support_low_overlap(
        blueprints: list[list[str]],
        target: int,
    ) -> bool:
        """Only enforce strong diversity when the grounded pool can supply it."""
        if len(blueprints) < target:
            return False
        selected = [set(value) for value in blueprints[:target]]
        return all(
            len(left & right) / max(1, min(len(left), len(right))) <= 0.5
            for index, left in enumerate(selected)
            for right in selected[index + 1 :]
        )

    def _style_accent_goal(self, state: dict[str, Any]) -> str:
        """Ask for grounded styling layers when the request explicitly wants personality."""
        request = str(state.get("request") or "").lower()
        markers = ("个性", "创意", "设计感", "有特点", "unique", "creative", "statement")
        if not any(marker in request for marker in markers):
            return ""
        facts = state.get("environment_facts")
        prefetched = list(getattr(facts, "request_candidates", None) or [])
        desired = desired_features_for_request(request)
        professional = is_professional_request(request)
        asks_for_outerwear = any(
            marker in request
            for marker in ("外层", "外套", "户外", "室外", "coat", "jacket", "outerwear", "outdoor")
        )
        accent_slots = (
            {"bag", "accessory"}
            if professional and not asks_for_outerwear and "warm" not in desired
            else {"outerwear", "bag", "accessory"}
        )
        accent_ids = [
            str(item.item_id)
            for item in prefetched
            if infer_slot(str(item.item_type)) in accent_slots
            and _item_allowed_for_batch(request, item)
            and not (
                infer_slot(str(item.item_type)) == "outerwear"
                and "warm" in item_feature_evidence(item)
                and "warm" not in desired
            )
        ][:6]
        available = "、".join(accent_ids) if accent_ids else "预取候选中的设计细节单品"
        return (
            "用户明确要求个性表达。核心参考只是基础，不得原样停在基础三件式；"
            "每套应在事实支持下加入或突出一个主亮点，而不是堆叠多个亮点。"
            "如果上装或下装已经有鲜明颜色、条纹、刺绣、格纹、提花或层叠设计，"
            "不要再叠加同一鲜艳颜色的外套或第二件强图案单品；优先用职业感中性色核心，"
            "再用一个包或配饰收尾。"
            "首套优先保留程序参考中职业证据最强的核心，不要为了显得有个性而替换为第二件图案核心。"
            "室内职业请求未要求外套时，不要额外添加信息不明的外套，用包或配饰完成亮点。"
            f"可优先检查的外套/包/配饰 id：{available}。不得臆造材质、版型或单品 id。"
            "非低温请求不要仅为了增加层次而叠加明确保暖的厚重外层。"
        )

    @staticmethod
    def _walking_travel_goal(state: dict[str, Any]) -> str:
        request = str(state.get("request") or "")
        if not _is_walking_context(
            request,
            state.get("semantic_fit_goals") or [],
        ) or is_professional_request(request):
            return ""
        return (
            "以下是程序的生成建议，不是用户新增的硬性要求。多日步行旅行按胶囊搭配考虑；"
            "核心衣物优先选择有棉、亚麻、针织、弹力、宽松、口袋或休闲证据的单品，"
            "避免紧身迷你裙、蕾丝礼服感上装、金属粗花呢和重度破洞等长时间步行风险。"
            "至少让两套复用同一双有舒适证据的鞋或同一个适合随身携带的包，"
            "包优先斜挎、双肩、托特、水桶或单肩结构，避免手拿晚宴包。"
            "每套 reasoning 只说明本套事实与步行依据；不要提前写方案编号、日期或跨套复用关系。"
            "最终排序与复用说明由程序根据最终单品集合计算。"
        )

    @staticmethod
    def _core_signature(items: list[Any]) -> tuple[str, ...]:
        """Match the evaluator's definition of a meaningful outfit change."""
        return tuple(
            sorted(
                str(item.item_id)
                for item in items
                if infer_slot(str(item.item_type)) not in _OPTIONAL_DIVERSITY_SLOTS
            )
        )

    def _validation_issues(
        self,
        state: dict[str, Any],
        draft: Any,
        seen: set[tuple[str, ...]],
        seen_core: set[tuple[str, ...]],
        *,
        enforce_core_diversity: bool,
    ) -> list[str]:
        if draft is None or not draft.outfit.item_ids:
            return ["候选为空"]
        signature = tuple(sorted(draft.outfit.item_ids))
        if signature in seen:
            return ["候选与已生成搭配完全重复"]
        core_signature = self._core_signature(draft.outfit.items)
        if enforce_core_diversity and core_signature in seen_core:
            return ["候选只更换了包或配饰，核心衣物与已有搭配重复"]
        if enforce_core_diversity and any(
            len(set(core_signature) & set(previous))
            / max(1, min(len(core_signature), len(previous)))
            > 0.5
            for previous in seen_core
        ):
            return ["候选复用了已有搭配中过多核心衣物"]
        slots = {infer_slot(str(item.item_type)) for item in draft.outfit.items}
        missing_slots = missing_required_slots(
            draft.outfit.items, state.get("semantic_required_slots") or [],
        )
        semantic_issues = semantic_constraint_issues(
            draft.outfit.items, state.get("semantic_item_constraints") or [],
            slot_choices=state.get("semantic_slot_choices"), required_slots=state.get("semantic_required_slots"),
        )
        semantic_issues.extend(slot_choice_issues(slots, state.get("semantic_slot_choices")))
        if semantic_issues:
            return semantic_issues
        if missing_slots:
            return ["缺少用户明确要求的类别：" + ",".join(missing_slots)]
        if "footwear" not in slots or not (
            "one_piece" in slots or {"top", "bottom"} <= slots
        ):
            return ["候选缺少完整核心结构"]
        physical = self.environment.check_environment(draft)
        if not physical.valid:
            return ["物理校验未通过：" + "；".join(physical.issues)]
        selected = self.environment.wardrobe_items_for(list(draft.outfit.item_ids))
        request = str(state.get("request") or "")
        if requires_professional_core_evidence(request):
            conflicts = [
                item.name or item.item_id
                for item in selected
                if professional_item_signal(item)[1] > 0
            ]
            if conflicts:
                return ["职业场景存在明确单品冲突：" + "、".join(conflicts[:3])]
        cold_conflicts = [
            item.name or item.item_id
            for item in selected
            if cold_weather_item_conflict(request, item)
        ]
        if cold_conflicts:
            return ["低温场景存在露趾或凉鞋冲突：" + "、".join(cold_conflicts[:3])]
        missing = missing_feature_requirements(
            request,
            selected,
            available_items=self.environment.wardrobe_items,
        )
        missing = [
            requirement
            for requirement in missing
            if not semantic_capability_covers_feature(
                requirement.feature,
                state.get("semantic_fit_goals") or [],
            )
        ]
        return [requirement.reason for requirement in missing]

    def _record_review_failure(self, start_index: int, candidate_count: int, error: Exception) -> None:
        """Record failures even when review setup failed before diagnostics."""
        if len(self.review_diagnostics) <= start_index:
            self.review_diagnostics.append({"candidate_count": candidate_count})
        self.review_diagnostics[-1].update(status="failed", error_type=type(error).__name__)

    def _review_batch(
        self,
        state: dict[str, Any],
        candidates: list[dict[str, Any]],
        intent: Any,
        *,
        phase: str = "candidate_pool",
        retained: list[dict[str, Any]] | None = None,
        previous: list[dict[str, Any]] | None = None,
    ) -> list[ReviewResult] | None:
        return BatchOutfitReviewer(self.runtime, self.review_diagnostics).review(
            state, candidates, intent, phase=phase, retained=retained, previous=previous,
        )

    @staticmethod
    def _calibrate_walking_travel_review(
        state: dict[str, Any],
        candidate: dict[str, Any],
        review: ReviewResult,
    ) -> ReviewResult:
        """Compatibility hook: do not override a reviewed scene with keywords."""
        return review
