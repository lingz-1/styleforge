"""Bounded master/sub-agent orchestration for the production task path.

The semantic router is the request-facing main agent: it owns task intent and
produces the immutable ``TaskSpec``.  This module compiles that LLM-owned
semantic result plus verified runtime facts into a small execution plan.  The
compiler does not re-interpret user text and therefore cannot silently replace
the semantic route with a second rule router.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from styleforge.agentic.agentic_contract import AgentHandoffResult


ExecutionMode = Literal[
    "clarification",
    "infeasible",
    "direct_styling",
    "research_then_styling",
    "batch_recommendation",
    "research_then_batch",
    "extension",
]


class MasterExecutionPlan(BaseModel):
    """Auditable plan emitted by the semantic main-agent boundary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task_type: str
    mode: ExecutionMode
    agents: tuple[str, ...]
    target_candidates: int = Field(default=1, ge=1, le=3)
    needs_external_research: bool = False
    max_revision_rounds: int = Field(default=1, ge=0, le=1)
    max_model_calls: int = Field(default=4, ge=0, le=9)
    max_elapsed_seconds: float = Field(default=30.0, ge=0.0, le=60.0)
    max_single_model_call_seconds: float = Field(default=15.0, ge=0.0, le=30.0)
    planner_source: Literal["llm_semantic_route"] = "llm_semantic_route"
    reason: str = ""


def compile_master_plan(
    *,
    task_type: str,
    target_candidates: int = 1,
    needs_external_research: bool = False,
    needs_clarification: bool = False,
    infeasible_reason: str = "",
    batch_enabled: bool = True,
    modify_call_timeout: float = 15.0,
) -> MasterExecutionPlan:
    """Compile an authoritative semantic route into bounded agent work.

    ``task_type`` and clarification come from the LLM semantic route;
    ``needs_external_research`` and ``infeasible_reason`` come from verified
    grounding/inventory facts.  No keyword classification happens here.
    """

    target = max(1, min(3, int(target_candidates)))
    if needs_clarification:
        return MasterExecutionPlan(
            task_type=task_type,
            mode="clarification",
            agents=(),
            target_candidates=target,
            max_revision_rounds=0,
            max_model_calls=0,
            max_elapsed_seconds=0.0,
            max_single_model_call_seconds=0.0,
            reason="semantic_route_requires_clarification",
        )
    if infeasible_reason:
        return MasterExecutionPlan(
            task_type=task_type,
            mode="infeasible",
            agents=(),
            target_candidates=target,
            max_revision_rounds=0,
            max_model_calls=0,
            max_elapsed_seconds=0.0,
            max_single_model_call_seconds=0.0,
            reason=infeasible_reason,
        )
    if task_type == "outfit_modify":
        # Reserve time for both styling and review within the plan's hard limits.
        call_seconds = min(30.0, max(0.05, modify_call_timeout))
        return MasterExecutionPlan(
            task_type=task_type,
            mode="direct_styling",
            agents=("stylist", "critic"),
            target_candidates=1,
            # Three stylist calls, one review and one bounded protocol repair.
            max_model_calls=5,
            max_single_model_call_seconds=call_seconds,
            max_elapsed_seconds=max(30.0, 2 * call_seconds),
            reason="modify_current_outfit_without_manager_replanning",
        )
    if task_type == "outfit_recommend":
        if target > 1 and batch_enabled:
            if needs_external_research:
                return MasterExecutionPlan(
                    task_type=task_type,
                    mode="research_then_batch",
                    agents=("research", "research_synthesizer", "stylist_batch", "critic_batch"),
                    target_candidates=target,
                    needs_external_research=True,
                    max_model_calls=8,
                    max_elapsed_seconds=45.0,
                    reason="external_context_required_before_batched_styling",
                )
            return MasterExecutionPlan(
                task_type=task_type,
                mode="batch_recommendation",
                agents=("stylist_batch", "critic_batch"),
                target_candidates=target,
                max_model_calls=5,
                reason="generate_and_review_the_full_slate_in_batches",
            )
        if needs_external_research:
            return MasterExecutionPlan(
                task_type=task_type,
                mode="research_then_styling",
                agents=("research", "research_synthesizer", "stylist", "critic"),
                target_candidates=target,
                needs_external_research=True,
                max_model_calls=7,
                max_elapsed_seconds=45.0,
                reason="external_context_required_before_direct_styling",
            )
        return MasterExecutionPlan(
            task_type=task_type,
            mode="direct_styling",
            agents=("stylist", "critic"),
            target_candidates=target,
            needs_external_research=needs_external_research,
            max_model_calls=4,
            reason="single_candidate_direct_styling",
        )
    multi_item_advice = task_type == "item_advice" and target > 1
    return MasterExecutionPlan(
        task_type=task_type,
        mode="extension",
        agents=("extension",),
        target_candidates=target if multi_item_advice else 1,
        needs_external_research=needs_external_research,
        # Multi-look item advice may need generation, one Critic pass, one
        # repair and one re-review after the ordinary extension steps.
        max_model_calls=7 if multi_item_advice else 5,
        max_elapsed_seconds=45.0 if multi_item_advice else 30.0,
        reason=("multi_look_item_advice_with_bounded_revision"
                if multi_item_advice else "specialized_non_generative_task"),
    )


class BoundedMasterOrchestrator:
    """Execute only the sub-agents named in a ``MasterExecutionPlan``."""

    def __init__(
        self,
        *,
        direct_styling: Any,
        batch_recommendation: Any,
        research: Any,
        extension: Any,
        evidence_store: Any | None = None,
    ) -> None:
        self.direct_styling = direct_styling
        self.batch_recommendation = batch_recommendation
        self.research = research
        self.extension = extension
        self.evidence_store = evidence_store

    def invoke(
        self,
        state: dict[str, Any],
        plan: MasterExecutionPlan,
    ) -> dict[str, Any]:
        plan_payload = plan.model_dump(mode="json")
        if plan.mode == "clarification":
            return {
                **state,
                "status": "needs_clarification",
                "clarification_question": str(
                    state.get("route_clarification_question")
                    or "请补充场景和着装要求后再继续。"
                ),
                "master_plan": plan_payload,
            }
        if plan.mode == "infeasible":
            return {
                **state,
                "status": "infeasible",
                "infeasible_reason": plan.reason,
                "candidates": [],
                "master_plan": plan_payload,
            }

        working = dict(state)
        if plan.mode in {"research_then_batch", "research_then_styling"}:
            # A LangGraph subgraph returns only fields declared by its private
            # state contract. Merge its products onto the parent state so the
            # next specialist still receives base_draft/environment facts.
            research_outcome = self.research.invoke(working)
            working = {**working, **research_outcome}
            evidence = working.get("research_evidence")
            if evidence is not None and self.evidence_store is not None:
                self.evidence_store.save(evidence, str(state.get("run_id") or ""))
            handoff = working.get("handoff_result")
            if isinstance(handoff, AgentHandoffResult) and handoff.status != "COMPLETED":
                status = (
                    "needs_clarification"
                    if handoff.status == "NEEDS_CLARIFICATION"
                    else "agent_protocol_error"
                )
                clarification = getattr(handoff, "clarification", None)
                question = str(getattr(clarification, "question", "") or "")
                return {
                    **working,
                    "status": status,
                    "clarification_question": question,
                    "master_plan": plan_payload,
                }

        if plan.mode in {"batch_recommendation", "research_then_batch"}:
            outcome = self.batch_recommendation.invoke(
                working,
                target_candidates=plan.target_candidates,
            )
            if outcome is None:
                return {
                    **working,
                    "status": "batch_failed",
                    "batch_failure_reason": "missing_batch_result",
                    "candidates": [],
                    "master_plan": plan_payload,
                }
            return {**outcome, "master_plan": plan_payload}
        if plan.mode in {"direct_styling", "research_then_styling"}:
            return {
                **self.direct_styling.invoke(working),
                "master_plan": plan_payload,
            }
        if plan.mode == "extension":
            outcome = self.extension.invoke(working)
            extension_result = outcome.get("extension_result") or {}
            status = str(extension_result.get("status") or "")
            if status and not outcome.get("status"):
                outcome["status"] = status
            return {**outcome, "master_plan": plan_payload}
        raise ValueError(f"Unsupported master execution mode: {plan.mode}")
