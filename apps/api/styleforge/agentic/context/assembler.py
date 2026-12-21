"""ContextAssembler: pull the dynamic context sources into a PromptContext.

Runs inside the AgentRuntime *before every Model Call* (frozen #15) — the Main
Graph's BootstrapContext only initialises thread / user / environment base
facts. Freshly-produced ResearchEvidence, staged candidates and critic
feedback must therefore be re-assembled here on the next agent turn.

The visibility policy decides *what may be seen*; this assembler only reads
those gated sources from the Execution State and carries them over. Anything
an agent may not see is never even read from state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from styleforge.agentic.agentic_contract import ResearchEvidence
from styleforge.agentic.context.visibility import AgentContextView, ContextVisibilityPolicy
from styleforge.models.agentic_contract import EnvironmentFacts, PlanState, UserIntent
from styleforge.agentic.task_spec import task_spec_state
from styleforge.services.requirement_evidence import ProductEvidenceRuntimeContext


@dataclass
class PromptContext:
    """The assembled dynamic context for ONE model call (C/D layers).

    ``view`` records which sources were enabled so the PromptAssembler renders
    exactly those sections — never re-deriving, never leaking a hidden source.
    """

    view: AgentContextView | None = None
    authoritative_task_spec: bool = False
    batch_instruction: str = ""
    scenarios: list[str] = field(default_factory=list)
    user_request: str = ""
    task_type: str = ""
    semantic_required_slots: list[str] = field(default_factory=list)
    semantic_slot_choices: list[dict[str, Any]] = field(default_factory=list)
    semantic_preserve_slots: list[str] = field(default_factory=list)
    semantic_target_slots: list[str] = field(default_factory=list)
    semantic_item_constraints: list[dict[str, Any]] = field(default_factory=list)
    semantic_fit_goals: list[dict[str, Any]] = field(default_factory=list)
    semantic_preflight_issues: list[str] = field(default_factory=list)
    product_evidence: ProductEvidenceRuntimeContext | None = None
    goal: str = ""
    plan: PlanState | None = None
    environment_facts: EnvironmentFacts | None = None
    user_intent: UserIntent | None = None
    auto_submit_after_modify: bool = False
    research_evidence: ResearchEvidence | None = None
    # the Research subgraph's private RawEvidenceBuffer — only the Evidence
    # Synthesizer's view enables this (frozen #18/#22).
    raw_evidence: list[dict[str, Any]] = field(default_factory=list)
    # execute-side precomputed deterministic facts for extension tasks
    # (Agent1TaskOutput.model_dump(mode="json")); only the Extension view enables it.
    extension_facts: dict[str, Any] | None = None
    candidates: list[dict[str, Any]] = field(default_factory=list)
    batch_candidates: list[dict[str, Any]] = field(default_factory=list)
    batch_review_context: dict[str, Any] | None = None
    batch_revision_context: dict[str, Any] | None = None
    revision_evidence_index: str = ""
    revision_category_notes: dict[int, str] = field(default_factory=dict)
    working_draft: Any = None
    base_draft: Any = None
    thread_context: dict[str, Any] | None = None
    memories: list[Any] = field(default_factory=list)
    # H3a: the deterministic grounding context (date / city / decision) — a
    # separate C-layer section, not coupled to ``environment_facts``.
    grounding: dict[str, Any] | None = None
    loaded_skills: list[str] = field(default_factory=list)
    # D-layer, subgraph-private: an agent's own recent tool observations and the
    # last gate feedback it must replan on (frozen #9, gate loop).
    tool_observations: list[dict[str, Any]] = field(default_factory=list)
    gate_feedback: str | None = None
    # Opt-in SRCC group D: a deterministic projection of authoritative state
    # and a complete (masked + latest raw) observation view. Defaults keep the
    # existing rolling recent-observation behavior byte-for-byte.
    state_projection_summary: str = ""
    tool_free_projection: bool = False
    state_aware_observations: bool = False


class ContextAssembler:
    def __init__(
        self,
        visibility: ContextVisibilityPolicy | None = None,
        memory_retriever: Any | None = None,
    ) -> None:
        self.visibility = visibility or ContextVisibilityPolicy()
        # H3a-4: when injected, layered Top-K recall of ``raw_preferences``
        # replaces the ``recalled_memories`` passthrough (retriever wins by
        # convention, documented in the plan). Default None keeps the existing
        # 700+ tests on the legacy fallback — zero changes.
        self.memory_retriever = memory_retriever

    def assemble(self, agent: str, state: dict[str, Any]) -> PromptContext:
        """Read the Execution State through the agent's visibility view."""
        view = self.visibility.view_for(agent)
        has_task_spec = state.get("task_spec") is not None
        state = {**state, **task_spec_state(state.get("task_spec"))}
        context = PromptContext(view=view, authoritative_task_spec=has_task_spec)
        if view.user_request:
            if agent == "stylist_batch":
                context.batch_instruction = str(state.get("batch_instruction") or "")
            if agent in {"stylist_batch", "critic_batch"}:
                from styleforge.orchestration.scenario_stages import scene_list
                context.scenarios = scene_list(state.get("request") or "", state.get("scenarios") or [])
            context.user_request = state.get("request", "")
            context.semantic_required_slots = list(state.get("semantic_required_slots") or [])
            context.semantic_slot_choices = list(state.get("semantic_slot_choices") or [])
            context.semantic_preserve_slots = list(state.get("semantic_preserve_slots") or [])
            context.semantic_target_slots = list(state.get("semantic_target_slots") or [])
            context.semantic_item_constraints = list(state.get("semantic_item_constraints") or [])
            context.semantic_fit_goals = list(state.get("semantic_fit_goals") or [])
            context.semantic_preflight_issues = list(state.get("semantic_preflight_issues") or [])
        if view.product_evidence and state.get("batch_context_product_evidence"):
            context.product_evidence = ProductEvidenceRuntimeContext.model_validate(
                state["batch_context_product_evidence"]
            )
        if view.task_type or (view.user_request and has_task_spec):
            context.task_type = state.get("task_type", "")
        if view.user_request or view.goal:
            context.goal = state.get("goal", "")
        if view.plan:
            context.plan = state.get("plan")
        if view.environment_facts:
            context.environment_facts = state.get("environment_facts")
        if view.user_intent:
            context.user_intent = state.get("user_intent")
        if agent == "stylist":
            context.auto_submit_after_modify = bool(state.get("auto_submit_after_modify"))
        if view.research_evidence:
            context.research_evidence = state.get("research_evidence")
        if view.raw_evidence:
            context.raw_evidence = list(state.get("raw_evidence") or [])
        if view.extension_facts:
            context.extension_facts = state.get("extension_facts")
        if view.candidates:
            context.candidates = list(state.get("candidates") or [])
        if view.batch_candidates:
            context.batch_candidates = list(state.get("batch_candidates") or [])
            context.batch_review_context = state.get("batch_review_context")
        if view.batch_revision_context:
            context.batch_revision_context = state.get("batch_revision_context")
        if view.drafts:
            context.working_draft = state.get("working_draft")
            context.base_draft = state.get("base_draft")
        if view.thread_context:
            context.thread_context = state.get("thread_context")
        if view.memories:
            # Raw preferences are the request snapshot; derive a role-specific
            # view on every call. A Stylist-shaped task_preferences snapshot
            # must never be shared unchanged with Research or Critic.
            if self.memory_retriever is not None and "raw_preferences" in state:
                context.memories = self.memory_retriever.retrieve(agent, state)
            elif "task_preferences" in state:
                context.memories = list(state["task_preferences"] or [])
            else:
                context.memories = list(state.get("recalled_memories") or [])
        if view.grounding:
            context.grounding = state.get("grounding_context")
            if agent in {"critic", "critic_batch"} and context.grounding:
                # The system clock and planner decisions are not user needs.
                # Explicit dates/locations and researched weather remain visible.
                context.grounding = {
                    key: value for key, value in context.grounding.items()
                    if key not in {"current_date", "decision", "missing"}
                } or None
        if view.trajectory:
            context.tool_observations = list(state.get("tool_observations") or [])
        if view.gate_feedback:
            context.gate_feedback = state.get("gate_feedback")
        context.loaded_skills = list(state.get("loaded_skills") or [])
        return context
