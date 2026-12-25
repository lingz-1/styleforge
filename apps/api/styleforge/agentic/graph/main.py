"""Direct styling graph: bootstrap → Stylist/Critic chain → result.

Current direct graph:
    START → bootstrap → Stylist subgraph → route on AgentHandoffResult:
        COMPLETED          → Environment Gate → Critic → PASS → StageCandidate
                             → Goal Gate (enough?) → YES → end(DONE)
                                                    → NO  → ResetCandidateDraft → Stylist
                             Critic FAIL / Env fail → gate_feedback → Stylist (replan)
        NEEDS_CLARIFICATION → ClarificationNode (Main-Graph owned, frozen #20) → end
        PROTOCOL_ERROR     → end(AGENT_PROTOCOL_ERROR, frozen #21)

The Main Graph owns the entire verification chain (Environment Gate → Critic →
StageCandidate → enough?); subgraphs only produce.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from styleforge.agentic.agentic_contract import (
    AgentHandoffResult,
    ClarificationRequest,
    StyleForgeState,
)
from styleforge.agentic.agents.critic.graph import make_critic_node
from styleforge.agentic.candidate_revision import restore_revision
from styleforge.agentic.context.grounding import pending_field_for_question
from styleforge.agentic.agents.stylist.graph import build_stylist_subgraph
from styleforge.agentic.gates.environment import make_environment_gate
from styleforge.agentic.intent_constraints import (
    cold_weather_item_conflict,
    desired_features_for_request,
    explicit_modify_target_slots,
    explicit_feature_requirements,
    is_professional_request,
    item_feature_evidence,
    requested_positive_color,
    missing_required_slots,
    professional_item_signal,
    relaxed_outdoor_item_risk,
)
from styleforge.agentic.gates.goal import make_goal_gate
from styleforge.agentic.modify_comparison import rank_replacements
from styleforge.agentic.runtime.agent_runtime import AgentRuntime, ContextLimitError
from styleforge.llm.client import LlmUnavailable
from styleforge.core.categories import infer_slot
from styleforge.orchestration.semantic_constraints import item_satisfies_constraints
from styleforge.models.agentic_contract import ModifyOp, ModifyPlan

# Staged candidate entries (frozen #19: STAGED + run_id, never persisted here).
# DEGRADED_ACCEPTED: the bounded-replan budget force-accepted a physically-valid
# candidate the Critic kept rejecting (finite wardrobe can't always yield a
# third distinct direction). Logged honestly — never a fabricated PASS.
_CANDIDATE_STATUS_STAGED = "STAGED"
_CANDIDATE_STATUS_DEGRADED = "DEGRADED_ACCEPTED"

# Bounded replan budget per candidate (frozen #7 diversity). A real provider
# keeps trying to satisfy the Critic; with a finite wardrobe the third
# candidate can drift into an unbounded "similar → rejected → retry" loop.
# After this many consecutive rejections the gate accepts the physically-valid
# candidate (flagged in gate_feedback) instead of looping forever.
# Initial rejection permits one revision; the second rejection terminates the
# loop via grounded recovery/degraded acceptance. This is "one revision", not
# "one total critic rejection".
MAX_CRITIC_RETRIES = 2


def _critic_has_hard_constraint_violation(state: StyleForgeState) -> bool:
    """Separate objective constraint failures from subjective quality misses."""
    if state.get("critic_assessment", {}).get("constraint_status") != "violated":
        return False
    if state.get("semantic_item_constraints") or state.get("semantic_slot_choices"):
        return True
    fit_goals = [
        row for row in state.get("semantic_fit_goals") or []
        if isinstance(row, dict) and row.get("priority", "required") == "required"
    ]
    if fit_goals:
        # "更正式/更柔和" is a comparative aesthetic direction. A weak match
        # should lower quality and permit an honest degraded delivery, not be
        # treated like contradicted waterproof/support evidence.
        product_goals = [
            row for row in fit_goals
            if str(row.get("evidence_basis") or "") == "product_verification"
        ]
        if not product_goals:
            return False
        # The deterministic evidence matrix is the authority for product
        # facts. If every product row is supported, a separate subjective
        # visible-assessment miss must not turn the whole review into a hard
        # failure. Older/fake states without diagnostics remain conservative.
        for diagnostic in reversed(list(state.get("critic_diagnostics") or [])):
            reviews = diagnostic.get("reviews") if isinstance(diagnostic, dict) else None
            if not isinstance(reviews, list) or not reviews:
                continue
            fact_check = reviews[0].get("fact_check") if isinstance(reviews[0], dict) else None
            objective = fact_check.get("objective_evidence") if isinstance(fact_check, dict) else None
            rows = objective.get("rows") if isinstance(objective, dict) else None
            if isinstance(rows, list) and rows:
                return any(str(row.get("status") or "") != "supported" for row in rows)
        return True
    # Without structured metadata, remain conservative: an explicit Critic
    # contradiction is the only available hard-constraint signal.
    return True


def _desired_features_for_request(request: str) -> set[str]:
    """Translate explicit user intent into deterministic recovery features."""
    return desired_features_for_request(request)


def _request_needs_outerwear(request: str, desired_features: set[str]) -> bool:
    text = (request or "").lower()
    explicit = ("外套", "大衣", "风衣", "雨衣", "coat", "jacket", "outerwear")
    weather_protection = bool({"waterproof", "warm", "windproof"}.intersection(desired_features))
    return any(marker in text for marker in explicit) or weather_protection


def _modify_target_slots(request: str) -> list[str]:
    """Slots explicitly named by a local modification request."""
    return explicit_modify_target_slots(request)


def _requested_positive_color(request: str) -> str:
    """Return the last non-negated explicit colour in a revision request."""
    return requested_positive_color(request)


def build_direct_styling_graph(
    runtime: AgentRuntime,
    *,
    environment: Any,
    target_candidates: int = 3,
):
    """Build the only supported Stylist/Critic execution graph."""
    return _build_direct_styling_graph(
        runtime,
        environment=environment,
        target_candidates=target_candidates,
    )


def _build_direct_styling_graph(
    runtime: AgentRuntime,
    *,
    environment: Any,
    target_candidates: int,
):
    """Build the bounded direct styling graph used by the Master orchestrator."""

    stylist_subgraph = build_stylist_subgraph(runtime)
    critic_node = make_critic_node(runtime)
    environment_gate = make_environment_gate(environment)
    goal_gate = make_goal_gate(target_candidates)

    def bootstrap(state: StyleForgeState) -> dict[str, Any]:
        updates: dict[str, Any] = {}
        if state.get("route_needs_clarification"):
            question = str(state.get("route_clarification_question") or "").strip()
            updates["handoff_result"] = AgentHandoffResult(
                status="NEEDS_CLARIFICATION",
                clarification=ClarificationRequest(
                    question=(
                        question
                        or "请补充活动类型、场地或着装要求，我再据此搭配。"
                    ),
                    reason="semantic_router_identified_critical_gap",
                ),
                trace_summary={
                    "agent": "semantic_router",
                    "turns": 1,
                    "decisions": ["关键信息不足，先向用户澄清"],
                },
            )
        if state.get("working_draft") is None and state.get("base_draft") is not None:
            updates["working_draft"] = state["base_draft"]
        # BootstrapContext: the Environment's immutable request facts are
        # base facts for every agent view. Without them the Execution State
        # carries no wardrobe summary, so the Stylist's prompt has no item ids
        # to compose from — it falls back to blind search_wardrobe probing and
        # burns the whole step budget chasing a query. The facts travel with
        # the Environment runtime dependency, not the request state.
        if state.get("environment_facts") is None:
            facts = getattr(environment, "facts", None)
            if facts is not None:
                updates["environment_facts"] = facts
        return updates

    def critic(state: StyleForgeState) -> dict[str, Any]:
        result = critic_node(state)
        review = result["critic_result"]
        approved = review.approved
        if result.get("revision_terminal") or result.get("critic_assessment", {}).get("next_action") == "gather_evidence":
            return {**result, "gate_feedback": review.feedback, "revision_terminal": True,
                    "candidate_retries": state.get("candidate_retries", 0), "degraded_accept": not approved}
        protocol_failed = result.get("critic_assessment", {}).get("protocol_status") == "invalid"
        if protocol_failed:
            return {**result, "gate_feedback": review.feedback,
                    "candidate_retries": state.get("candidate_retries", 0), "degraded_accept": True}
        if not approved and not runtime.can_afford_calls(2, agents=("stylist", "critic")):
            return {**result, "gate_feedback": review.feedback, "degraded_accept": True,
                    "revision_budget_exhausted": True,
                    "candidate_retries": state.get("candidate_retries", 0)}
        retries = state.get("candidate_retries", 0) + (0 if approved else 1)
        if approved:
            feedback: str | None = None
        else:
            base = result["critic_result"].feedback or "；".join(result["critic_result"].issues)
            if retries >= MAX_CRITIC_RETRIES:
                # Budget exhausted — the next route_after_critic accepts the
                # candidate. Flag the degraded accept so the caller can tell a
                # genuinely-diverse set from a bounded one.
                feedback = f"{base}（已达多样性重试上限，本次接受该候选）"
            else:
                feedback = base
        # degraded_accept: the NEXT stage_candidate marks the entry honestly
        # (DEGRADED_ACCEPTED, not a fabricated PASS) when this accept was forced.
        degraded_accept = not approved and retries >= MAX_CRITIC_RETRIES
        return {
            **result,
            "gate_feedback": feedback,
            "candidate_retries": retries,
            "degraded_accept": degraded_accept,
            "revision_baseline": result.get("reviewed_candidate") if not approved else None,
        }

    def stylist(state: StyleForgeState) -> dict[str, Any]:
        try:
            return stylist_subgraph.invoke(state)
        except (LlmUnavailable, ContextLimitError):
            if not state.get("revision_baseline"):
                raise
            return {**restore_revision(state, "revision_generation_unavailable"),
                    "revision_failure": "revision_generation_unavailable"}

    def preserve_revision(state: StyleForgeState) -> dict[str, Any]:
        return restore_revision(state, state.get("revision_failure") or (
            "revision_invalid" if not state.get("environment_valid") else "revision_protocol_error"
        ))

    def stage_candidate(state: StyleForgeState) -> dict[str, Any]:
        draft = state["working_draft"]
        status = (
            _CANDIDATE_STATUS_DEGRADED
            if state.get("degraded_accept", False) or state.get("candidate_recovered", False)
            else _CANDIDATE_STATUS_STAGED
        )
        entry = {
            "status": status,
            "run_id": state.get("run_id", ""),
            "outfit": draft.outfit,
            "item_ids": list(draft.outfit.item_ids),
            "environment_valid": bool(state.get("environment_valid", False)),
            "review": state["critic_result"].model_dump(mode="json"),
            "_review_assessment": state.get("critic_assessment", {}),
            "_review_evidence_summary": state.get("critic_evidence_summary", ""),
            "_review_source": "critic" if state["critic_result"].dimension_scores else "neutral_fallback",
            "candidate_version": (state.get("reviewed_candidate") or {}).get("version", 1),
            "revision": dict(state.get("candidate_revision") or {}),
        }
        return {"candidates": list(state.get("candidates") or []) + [entry]}

    def reset_candidate_draft(state: StyleForgeState) -> dict[str, Any]:
        # Harness node (frozen #8): reset to the base draft — recommend: empty
        # base; modify: the original snapshot. NEVER to a previous candidate.
        # A fresh candidate also starts a fresh Critic-replan budget.
        return {
            "working_draft": state["base_draft"],
            "gate_feedback": None,
            "candidate_retries": 0,
            "revision_budget_exhausted": False,
            "revision_baseline": None,
            "reviewed_candidate": None,
            "revision_terminal": False,
            "revision_failure": "",
            "candidate_revision": {},
            "critic_evidence_summary": "",
            "critic_assessment": {},
            "degraded_accept": False,
            "candidate_recovered": False,
            "candidate_recovery_attempted": False,
            "candidate_recovery_issues": [],
            "intent_constraint_failed": False,
            "intent_constraint_issues": [],
        }

    def recover_grounded_candidate(state: StyleForgeState) -> dict[str, Any]:
        """Build one wardrobe-grounded candidate after an empty protocol failure."""
        wardrobe_items = list(getattr(environment, "wardrobe_items", None) or [])
        base_draft = state.get("base_draft")
        if not wardrobe_items or base_draft is None:
            return {
                "candidate_recovered": False,
                "candidate_recovery_attempted": True,
                "candidate_recovery_issues": ["wardrobe_or_base_draft_missing"],
            }

        request = str(state.get("request") or "").lower()
        recovery_context = " ".join(
            value for value in (request, str(state.get("gate_feedback") or "").lower())
            if value
        )
        # Critic feedback often names the rejected feature (for example
        # "运动紧身裤不协调"). It is diagnostic evidence, not positive user
        # intent, so only the user's request may create desired features.
        desired_features = _desired_features_for_request(request)
        desired_color = _requested_positive_color(request)
        professional_request = is_professional_request(recovery_context)
        celebration_request = any(
            marker in request
            for marker in (
                "生日", "聚会", "约会", "婚礼", "派对", "宴会",
                "birthday", "party", "date night",
            )
        )
        if "formal" in desired_features and "casual" in desired_features:
            # Dual-scene requests such as casual Friday + meeting need a
            # business-casual bridge, not a blanket penalty on formal items.
            avoided_features = {"sport"}
        elif any(marker in request for marker in ("休闲", "轻松", "烧烤", "野餐", "露营")):
            avoided_features = {"formal"}
        elif "formal" in desired_features:
            avoided_features = {"casual", "sport"}
        else:
            avoided_features = set()
        feedback_text = str(state.get("gate_feedback") or "").casefold()
        if any(
            marker in feedback_text
            for marker in (
                "非运动", "不要运动", "避免运动", "运动不协调",
                "运动紧身裤", "运动打底裤", "sport conflict",
            )
        ):
            avoided_features.add("sport")
        requirements = explicit_feature_requirements(request)
        prohibited = [requirement for requirement in requirements if requirement.prohibited]
        required = [requirement for requirement in requirements if not requirement.prohibited]

        by_slot: dict[str, list[Any]] = {}
        for item in wardrobe_items:
            if not item_satisfies_constraints(item, state.get("semantic_item_constraints")):
                continue
            by_slot.setdefault(infer_slot(item.item_type), []).append(item)

        prior_item_usage: dict[str, int] = {}
        for candidate in state.get("candidates") or []:
            for item_id in candidate.get("item_ids") or []:
                prior_item_usage[str(item_id)] = prior_item_usage.get(str(item_id), 0) + 1

        def best(
            slot: str,
            *,
            excluded_ids: set[str] | None = None,
        ) -> Any | None:
            candidates = by_slot.get(slot) or []
            excluded_ids = excluded_ids or set()
            candidates = [
                item
                for item in candidates
                if item.item_id not in excluded_ids
                if not any(
                    requirement.feature in item_feature_evidence(item)
                    for requirement in prohibited
                    if requirement.slot is None or requirement.slot == slot
                )
            ]
            if not candidates:
                return None

            non_conflicting = [
                item
                for item in candidates
                if not (
                    professional_request and professional_item_signal(item)[1] > 0
                )
                if not cold_weather_item_conflict(request, item)
            ]
            if non_conflicting:
                candidates = non_conflicting

            def candidate_rank(
                item: Any,
            ) -> tuple[int, int, int, int, int, int, int, int, int, int, str]:
                evidence = item_feature_evidence(item)
                item_text = f"{item.name} {item.description}".casefold()
                item_color = str(item.color or "").casefold()
                color_match = item_color == desired_color or (
                    desired_color == "blue" and item_color in {"blue", "navy"}
                )
                celebration_fit = 0
                if celebration_request:
                    celebration_fit += sum(
                        marker in item_text
                        for marker in (
                            "blouse", "lace", "ruffle", "wide leg", "trouser", "skirt",
                            "dress", "pump", "flat", "sandal", "clutch", "tote",
                            "蕾丝", "荷叶边", "阔腿", "西裤", "半身裙", "连衣裙", "平底鞋",
                        )
                    )
                    celebration_fit -= 2 * sum(
                        marker in item_text
                        for marker in (
                            "sport", "legging", "running", "distressed", "ripped", "gym",
                            "运动", "紧身裤", "跑步", "破洞", "做旧",
                        )
                    )
                required_matches = sum(
                    requirement.feature in evidence
                    for requirement in required
                    # Formality/minimalism describe the outfit as a whole and
                    # remain Critic-owned taste judgements. Treating them as a
                    # hard requirement on every slot pins recovery to the one
                    # explicitly tagged shirt/shoe and defeats diversity.
                    if requirement.feature not in {"formal", "minimal"}
                    if requirement.slot is None or requirement.slot == slot
                )
                professional_positive, professional_conflict = professional_item_signal(item)
                return (
                    int(bool(desired_color) and color_match),
                    required_matches,
                    celebration_fit,
                    -relaxed_outdoor_item_risk(request, item),
                    -professional_conflict if professional_request else 0,
                    # After hard requirements and literal conflicts are
                    # satisfied, rotate already-used core pieces before
                    # applying soft style preferences. Visual enrichment may
                    # legitimately label a safe office alternative as casual;
                    # that must not pin all three looks to one formal item.
                    -prior_item_usage.get(str(item.item_id), 0),
                    -len(avoided_features & evidence),
                    professional_positive if "formal" in desired_features else 0,
                    len(desired_features & evidence),
                    sum(token in item_text for token in desired_features),
                    item.item_id,
                )

            if state.get("task_type") == "outfit_modify" and base_draft and excluded_ids:
                # Keep explicit colour and required matches ahead of soft comparison.
                ordered = sorted(candidates, key=candidate_rank, reverse=True)
                mandatory = candidate_rank(ordered[0])[:2]
                eligible = [item for item in ordered if candidate_rank(item)[:2] == mandatory]
                return rank_replacements(
                    eligible, base_draft.outfit.items, [slot], request,
                    state.get("semantic_fit_goals") or [],
                )[0]
            return max(candidates, key=candidate_rank)

        one_piece = best("one_piece")
        footwear = best("footwear")
        one_piece_core = (
            [one_piece, footwear]
            if one_piece is not None and footwear is not None
            else None
        )
        separates = [best("top"), best("bottom"), footwear]
        separates_core = None if any(item is None for item in separates) else separates
        explicit_one_piece = any(
            marker in request for marker in ("连衣裙", "裙装", "dress")
        )

        def core_rank(items: list[Any]) -> tuple[int, int, int, int, int]:
            evidence = [item_feature_evidence(item) for item in items]
            color_matches = sum(
                bool(desired_color)
                and str(item.color or "").casefold() == desired_color
                for item in items
            )
            desired_matches = sum(len(desired_features & value) for value in evidence)
            avoided_matches = sum(len(avoided_features & value) for value in evidence)
            business_separates = int("formal" in desired_features and len(items) == 3)
            return color_matches, desired_matches, -avoided_matches, business_separates, -len(items)

        semantic_slots = set(state.get("semantic_required_slots") or [])
        if (explicit_one_piece or "one_piece" in semantic_slots) and one_piece_core is not None:
            selected = one_piece_core
        elif semantic_slots & {"top", "bottom"} and separates_core is not None:
            selected = separates_core
        elif one_piece_core is not None and separates_core is not None:
            selected = max((one_piece_core, separates_core), key=core_rank)
        elif one_piece_core is not None:
            selected = one_piece_core
        elif separates_core is not None:
            selected = separates_core
        else:
            return {
                "candidate_recovered": False,
                "candidate_recovery_attempted": True,
                "candidate_recovery_issues": ["complete_core_slots_unavailable"],
            }

        if any(marker in request for marker in ("配饰", "首饰", "accessory", "jewelry")):
            accessory = best("accessory")
            if accessory is not None:
                selected.append(accessory)
        if any(marker in request for marker in ("包", "bag")):
            bag = best("bag")
            if bag is not None:
                selected.append(bag)
        elif "完整" in request:
            # A structurally complete dress look only requires footwear, but a
            # grounded bag makes a user-requested "完整" look more actionable
            # without inventing an external product.
            bag = best("bag")
            if bag is not None:
                selected.append(bag)
        if _request_needs_outerwear(request, desired_features):
            outerwear = best("outerwear")
            if outerwear is not None:
                selected.append(outerwear)

        for slot in missing_required_slots(selected, state.get("semantic_required_slots") or []):
            item = best(slot)
            if item is not None:
                selected.append(item)

        if str(state.get("task_type") or "") == "outfit_modify":
            target_slots = list(
                dict.fromkeys(
                    [
                        requirement.slot
                        for requirement in requirements
                        if requirement.slot is not None
                    ]
                    + _modify_target_slots(request)
                )
            )
            preserved_slots = set(state.get("semantic_preserve_slots") or [])
            target_slots = [slot for slot in target_slots if slot not in preserved_slots]
            if not target_slots and desired_color:
                # A whole-look colour revision has no single target slot. Build
                # the smallest coherent core transition instead of adding a new
                # item onto an already occupied dress/separates structure.
                # A whole-look colour reversal may also need to remove or
                # replace a clashing outer layer. Keeping an unrelated jacket
                # can turn an otherwise coherent core into a double-denim or
                # off-scene look, so outerwear participates atomically here.
                core_slots = {"top", "bottom", "one_piece", "footwear", "outerwear"}
                selected_core = [
                    item for item in selected
                    if infer_slot(item.item_type) in core_slots
                    and infer_slot(item.item_type) not in preserved_slots
                ]
                selected_by_slot = {
                    infer_slot(item.item_type): item for item in selected_core
                }
                selected_ids = {item.item_id for item in selected_core}
                current_core = [
                    item for item in wardrobe_items
                    if item.item_id in base_draft.outfit.item_ids
                    and infer_slot(item.item_type) in core_slots
                    and infer_slot(item.item_type) not in preserved_slots
                ]
                ops: list[ModifyOp] = []
                replaced_slots: set[str] = set()
                added_ids: set[str] = set()
                for current in current_core:
                    slot = infer_slot(current.item_type)
                    if current.item_id in selected_ids:
                        continue
                    replacement = selected_by_slot.get(slot)
                    if replacement is not None and slot not in replaced_slots:
                        ops.append(ModifyOp(
                            action="replace",
                            item_id=current.item_id,
                            replacement_item_id=replacement.item_id,
                        ))
                        replaced_slots.add(slot)
                        added_ids.add(replacement.item_id)
                    else:
                        ops.append(ModifyOp(action="remove", item_id=current.item_id))
                base_ids = set(base_draft.outfit.item_ids)
                for item in selected_core:
                    if item.item_id not in base_ids and item.item_id not in added_ids:
                        ops.append(ModifyOp(action="add", item_id=item.item_id))
                        added_ids.add(item.item_id)
                if ops:
                    plan = ModifyPlan(
                        ops=ops,
                        reasoning=f"按用户整套配色要求切换为 {desired_color} 系协调核心",
                    )
                    recovered, issues = environment.modify_outfit(base_draft, plan)
                    if recovered is not None:
                        return {
                            "working_draft": recovered,
                            "handoff_result": None,
                            "gate_feedback": "模型未形成有效整套修改；已恢复为衣橱内可验证的配色核心",
                            "candidate_recovered": True,
                            "candidate_recovery_attempted": True,
                            "candidate_recovery_issues": [],
                        }
            if not target_slots:
                # Open-ended requests such as "make the whole look more casual"
                # still require at least one real delta. Pick the replaceable
                # slot with the largest evidence-backed style improvement while
                # preserving every other item in the base outfit.
                open_choices: list[tuple[tuple[int, int, int, int, int, int], str]] = []
                slot_priority = ("footwear", "outerwear", "top", "bottom", "one_piece")
                for priority, slot in enumerate(slot_priority):
                    current = next(
                        (
                            item
                            for item in wardrobe_items
                            if item.item_id in base_draft.outfit.item_ids
                            and infer_slot(item.item_type) == slot
                        ),
                        None,
                    )
                    if current is None:
                        continue
                    replacement = best(slot, excluded_ids={current.item_id})
                    if replacement is None:
                        continue
                    current_features = item_feature_evidence(current)
                    replacement_features = item_feature_evidence(replacement)
                    color_gain = int(
                        bool(desired_color)
                        and str(replacement.color or "").casefold() == desired_color
                    ) - int(
                        bool(desired_color)
                        and str(current.color or "").casefold() == desired_color
                    )
                    desired_gain = len(desired_features & replacement_features) - len(
                        desired_features & current_features
                    )
                    avoided_reduction = len(avoided_features & current_features) - len(
                        avoided_features & replacement_features
                    )
                    rank = (
                        color_gain,
                        desired_gain + avoided_reduction,
                        avoided_reduction,
                        desired_gain,
                        len(desired_features & replacement_features),
                        -priority,
                    )
                    open_choices.append((rank, slot))
                if open_choices:
                    target_slots = [max(open_choices)[1]]
            ops: list[ModifyOp] = []
            for slot in target_slots:
                current = next(
                    (
                        item
                        for item in wardrobe_items
                        if item.item_id in base_draft.outfit.item_ids
                        and infer_slot(item.item_type) == slot
                    ),
                    None,
                )
                replacement = best(
                    slot,
                    excluded_ids={current.item_id} if current is not None else set(),
                )
                if replacement is None:
                    return {
                        "candidate_recovered": False,
                        "candidate_recovery_attempted": True,
                        "candidate_recovery_issues": [f"required_{slot}_replacement_unavailable"],
                    }
                if current is None:
                    ops.append(ModifyOp(action="add", item_id=replacement.item_id))
                elif replacement.item_id != current.item_id:
                    ops.append(
                        ModifyOp(
                            action="replace",
                            item_id=current.item_id,
                            replacement_item_id=replacement.item_id,
                        )
                    )
            if not ops:
                return {
                    "candidate_recovered": False,
                    "candidate_recovery_attempted": True,
                    "candidate_recovery_issues": ["no_constrained_modify_replacement"],
                }
            plan = ModifyPlan(
                ops=ops,
                reasoning=f"按用户明确约束“{state.get('request', '')}”替换冲突槽位",
            )
            recovered, issues = environment.modify_outfit(base_draft, plan)
            if recovered is None:
                return {
                    "candidate_recovered": False,
                    "candidate_recovery_attempted": True,
                    "candidate_recovery_issues": list(issues),
                }
            return {
                "working_draft": recovered,
                "handoff_result": None,
                "gate_feedback": "模型候选违反明确约束；已恢复为衣橱内可验证的局部替换",
                "candidate_recovered": True,
                "candidate_recovery_attempted": True,
                "candidate_recovery_issues": [],
            }

        selected_facts = []
        for item in selected:
            matched = sorted(desired_features & item_feature_evidence(item))
            matched_text = f"，匹配 {','.join(matched)}" if matched else ""
            selected_facts.append(
                f"{item.name}（{infer_slot(item.item_type)}，{item.color or '颜色未知'}{matched_text}）"
            )
        plan = ModifyPlan(
            ops=[ModifyOp(action="add", item_id=item.item_id) for item in selected],
            reasoning=(
                f"基于当前衣橱按用户请求“{state.get('request', '')}”选择："
                + "；".join(selected_facts)
            ),
        )
        recovered, issues = environment.modify_outfit(base_draft, plan)
        if recovered is None:
            return {
                "candidate_recovered": False,
                "candidate_recovery_attempted": True,
                "candidate_recovery_issues": list(issues),
                "gate_feedback": "确定性候选恢复失败：" + "；".join(issues),
            }
        return {
            "working_draft": recovered,
            "handoff_result": None,
            "gate_feedback": "Stylist 协议预算耗尽；已从当前衣橱恢复可验证候选",
            "candidate_recovered": True,
            "candidate_recovery_attempted": True,
            "candidate_recovery_issues": [],
        }

    def clarification_node(state: StyleForgeState) -> dict[str, Any]:
        handoff = state["handoff_result"]
        question = handoff.clarification.question
        updates: dict[str, Any] = {
            "status": "needs_clarification",
            "clarification_question": question,
        }
        # H3a-3 pending_field (Question → Answer → Grounding continuity): a
        # city/date question deterministically names the ThreadGrounding field
        # the next bare reply answers — so round-2 "上海" (no 去X看 structure) is
        # still read as the destination. The field rides out via thread_context.
        field = pending_field_for_question(question)
        if field is not None:
            thread = dict(state.get("thread_context") or {})
            grounding = dict(thread.get("thread_grounding") or {})
            grounding["pending_field"] = field
            thread["thread_grounding"] = grounding
            updates["thread_context"] = thread
        return updates

    def end_node(state: StyleForgeState) -> dict[str, Any]:
        handoff = state.get("handoff_result")
        if handoff is not None and handoff.status == "PROTOCOL_ERROR":
            return {"status": "agent_protocol_error"}
        if state.get("clarification_question"):
            return {}  # clarification_node already set the status
        if state.get("status"):
            return {}  # an earlier terminal node already set the status
        return {"status": "done" if state.get("enough_candidates") else "ended"}

    def preflight_infeasible(state: StyleForgeState) -> dict[str, Any]:
        """Terminate on physical insufficiency only after semantic interpretation."""
        return {
            "status": "infeasible",
            "infeasible_reason": state.get("preflight_infeasible_reason")
            or "physical_preflight_failed",
            "candidates": [],
        }

    # routing -------------------------------------------------------------

    def route_after_stylist(state: StyleForgeState) -> str:
        if state.get("revision_baseline") and state.get("revision_terminal"):
            return "preserve_revision"
        handoff = state.get("handoff_result")
        if handoff is None:
            return "end_node"
        if handoff.status == "PROTOCOL_ERROR" and state.get("revision_baseline"):
            return "preserve_revision"
        if (
            handoff.status == "PROTOCOL_ERROR"
            and state.get("task_type") in {"outfit_recommend", "outfit_modify"}
            and not state.get("candidates")
        ):
            return "recover_candidate"
        return {
            "COMPLETED": "environment_gate",
            "NEEDS_CLARIFICATION": "clarification",
            "PROTOCOL_ERROR": "end_node",
        }[handoff.status]

    def route_after_recovery(state: StyleForgeState) -> str:
        return "environment_gate" if state.get("candidate_recovered") else "end_node"

    def route_after_environment(state: StyleForgeState) -> str:
        if state.get("environment_valid"):
            return "critic"
        if state.get("revision_baseline"):
            return "preserve_revision"
        if state.get("task_type") in {"outfit_recommend", "outfit_modify"} and state.get(
            "intent_constraint_failed"
        ):
            if not state.get("candidate_recovery_attempted"):
                return "recover_candidate"
            return "end_node"
        return "stylist"

    def route_after_critic(state: StyleForgeState) -> str:
        # A degraded delivery may miss the aesthetic quality line, but it may
        # never knowingly violate a user constraint.  This check must precede
        # every terminal/budget branch below; those branches historically
        # staged the last physically valid draft even when the Critic had
        # explicitly marked its constraint evidence as contradicted.
        if _critic_has_hard_constraint_violation(state):
            if (
                state.get("task_type") in {"outfit_recommend", "outfit_modify"}
                and not state.get("candidate_recovery_attempted")
            ):
                return "recover_candidate"
            return "end_node"
        if state.get("revision_terminal"):
            if (
                state.get("task_type") == "outfit_modify"
                and not state.get("candidate_recovery_attempted")
                and (state.get("candidate_revision") or {}).get("status")
                in {"preserved_original", "revision_failed"}
            ):
                return "recover_candidate"
            return "stage_candidate"
        if state.get("revision_budget_exhausted"):
            if (
                state.get("task_type") == "outfit_modify"
                and not state.get("candidate_recovery_attempted")
            ):
                return "recover_candidate"
            return "stage_candidate"
        if state.get("critic_assessment", {}).get("protocol_status") == "invalid":
            return "stage_candidate"
        if state["critic_result"].approved:
            if (
                state.get("task_type") == "outfit_recommend"
                and not state.get("candidate_recovered")
            ):
                draft = state.get("working_draft")
                outfit = getattr(draft, "outfit", None) if draft is not None else None
                current_set = frozenset(getattr(outfit, "item_ids", None) or [])
                prior_sets = {
                    frozenset(candidate.get("item_ids") or [])
                    for candidate in state.get("candidates") or []
                }
                if current_set and current_set in prior_sets:
                    return "recover_candidate"
            return "stage_candidate"
        if state.get("candidate_recovered"):
            # Recovery is the final deterministic fallback. Sending it back to
            # the Stylist would let a later model tool call mutate the recovered
            # item set while retaining candidate_recovered/recovery reasoning,
            # producing an internally inconsistent result. Keep the grounded
            # snapshot immutable and record the critic rejection as degraded.
            return "stage_candidate"
        if state.get("candidate_retries", 0) >= MAX_CRITIC_RETRIES:
            if (
                state.get("task_type") == "outfit_modify"
                and not state.get("candidate_recovery_attempted")
            ):
                return "recover_candidate"
            return "stage_candidate"
        return "stylist"

    def route_after_goal(state: StyleForgeState) -> str:
        return "end_node" if state.get("enough_candidates") else "reset_candidate_draft"

    # wiring --------------------------------------------------------------

    builder = StateGraph(StyleForgeState)
    builder.add_node("bootstrap", bootstrap)
    builder.add_node("stylist", stylist)
    builder.add_node("preserve_revision", preserve_revision)
    builder.add_node("environment_gate", environment_gate)
    builder.add_node("critic", critic)
    builder.add_node("stage_candidate", stage_candidate)
    builder.add_node("goal_gate", goal_gate)
    builder.add_node("reset_candidate_draft", reset_candidate_draft)
    builder.add_node("recover_candidate", recover_grounded_candidate)
    builder.add_node("clarification", clarification_node)
    builder.add_node("end_node", end_node)
    builder.add_node("preflight_infeasible", preflight_infeasible)

    builder.add_edge(START, "bootstrap")
    builder.add_conditional_edges(
        "bootstrap",
        lambda state: (
            "clarification"
            if state.get("route_needs_clarification")
            else "stylist"
        ),
        {
            "clarification": "clarification",
            "stylist": "stylist",
        },
    )

    builder.add_conditional_edges(
        "stylist",
        route_after_stylist,
        {
            "environment_gate": "environment_gate",
            "recover_candidate": "recover_candidate",
            "clarification": "clarification",
            "end_node": "end_node",
            "preserve_revision": "preserve_revision",
        },
    )
    builder.add_conditional_edges(
        "recover_candidate",
        route_after_recovery,
        {"environment_gate": "environment_gate", "end_node": "end_node"},
    )
    builder.add_conditional_edges(
        "environment_gate",
        route_after_environment,
        {
            "critic": "critic",
            "stylist": "stylist",
            "recover_candidate": "recover_candidate",
            "end_node": "end_node",
            "preserve_revision": "preserve_revision",
        },
    )
    builder.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "stage_candidate": "stage_candidate",
            "stylist": "stylist",
            "recover_candidate": "recover_candidate",
            "end_node": "end_node",
        },
    )
    builder.add_edge("stage_candidate", "goal_gate")
    builder.add_edge("preserve_revision", "stage_candidate")
    builder.add_conditional_edges(
        "goal_gate",
        route_after_goal,
        {"end_node": "end_node", "reset_candidate_draft": "reset_candidate_draft"},
    )
    builder.add_edge("reset_candidate_draft", "stylist")
    builder.add_edge("clarification", "end_node")
    builder.add_edge("end_node", END)
    return builder.compile()
