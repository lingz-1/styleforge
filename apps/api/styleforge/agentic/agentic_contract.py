"""Contracts used by the current bounded multi-agent execution path."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from styleforge.models.agentic_contract import InteractionContext, PlanState, UserIntent


class _LenientNulls(BaseModel):
    """Base for evidence models: treat explicit ``null`` as field-absent.

    Structured-output providers routinely emit ``"name": null`` for fields the
    model has no value for. pydantic's defaults only cover *missing* fields, so
    an explicit null trips ``str`` validation. Dropping nulls first lets the
    declared defaults (``""``) stand in — the same spirit as
    ``_clarification_before``.
    """

    @model_validator(mode="before")
    @classmethod
    def _drop_none_fields(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {key: item for key, item in value.items() if item is not None}
        return value


def _clarification_before(value: Any) -> Any:
    """Normalise a no-op clarification to None.

    Tool-calling providers routinely emit ``"clarification": {}`` (or a question
    left empty) when the agent does NOT want to clarify — the model has no "omit"
    syntax for an optional field it includes. Treating that as a real
    ClarificationRequest would fail ``question``-required validation and burn the
    whole protocol-error budget on a field the agent never meant to set.
    """
    if isinstance(value, dict) and not (value.get("question") or "").strip():
        return None
    return value


# ── Clarification (NEED_USER payload, shared across all agents) ────────────

class ClarificationRequest(BaseModel):
    """The payload every ``NEED_USER`` decision must carry (frozen #16)."""

    question: str  # surfaced by the Main Graph's ClarificationNode as {status, question}
    reason: str | None = None


# ── Per-Agent Decision contracts ───────────────────────────────────────────
# The model outputs a *text decision block* plus native tool calls; the
# AgentRuntime validates the control/tool combination against these schemas.

class ResearchDecision(BaseModel):
    """Research decides when it has investigated enough (frozen #6/#18)."""

    model_config = ConfigDict(
        json_schema_extra={"required": ["decision_summary", "control", "intent"]}
    )

    decision_summary: str
    control: Literal["CONTINUE", "RESEARCH_COMPLETE", "NEED_USER"]
    intent: UserIntent | None = None
    clarification: ClarificationRequest | None = None  # NEED_USER → required
    _empty_clarification = field_validator("clarification", mode="before")(
        staticmethod(_clarification_before)
    )


class StylistDecision(BaseModel):
    """Stylist decides when a candidate is ready (frozen #8)."""

    model_config = ConfigDict(
        json_schema_extra={"required": ["decision_summary", "control", "intent"]}
    )

    decision_summary: str
    control: Literal["CONTINUE", "CANDIDATE_READY", "NEED_USER"]
    intent: UserIntent | None = None
    clarification: ClarificationRequest | None = None  # NEED_USER → required
    _empty_clarification = field_validator("clarification", mode="before")(
        staticmethod(_clarification_before)
    )


class ExtensionDecision(BaseModel):
    """Extension decides when the analysis is ready to synthesize (frozen).

    Extension runs no outfit verification chain: it either keeps investigating
    (CONTINUE), ships the synthesized task result (READY), or suspends for the
    user (NEED_USER) — e.g. ITEM_ADVICE with an ambiguous anchor item.
    """

    model_config = ConfigDict(
        json_schema_extra={"required": ["decision_summary", "control", "intent"]}
    )

    decision_summary: str
    control: Literal["CONTINUE", "READY", "NEED_USER"]
    intent: UserIntent | None = None
    clarification: ClarificationRequest | None = None  # NEED_USER → required
    _empty_clarification = field_validator("clarification", mode="before")(
        staticmethod(_clarification_before)
    )


# ── Harness-side state-machine check (frozen #16/#14) ───────────────────────
# The frozen contracts are enforced *here*, not in pydantic field validators,
# so the exact same rules run on every decision, every re-entry, and on
# reconstructed decisions. The AgentRuntime calls this before acting on a
# decision and treats any violation as AGENT_PROTOCOL_ERROR.

def check_decision_contract(decision: BaseModel) -> list[str]:
    """Validate a decision against its agent state machine.

    Returns the list of protocol violations (empty = legal). Rules:
      Research/Stylist/Extension: NEED_USER requires clarification;
                   clarification is only meaningful with NEED_USER.
    """
    if isinstance(decision, (ResearchDecision, StylistDecision, ExtensionDecision)):
        if decision.control == "NEED_USER":
            if decision.clarification is None or not decision.clarification.question.strip():
                return ["NEED_USER requires a clarification.question"]
            return []
        if decision.clarification is not None:
            return ["clarification is only meaningful with NEED_USER"]
        return []
    return [f"unknown decision type: {type(decision).__name__}"]


# ── Subgraph → Parent envelope (frozen #20/#21) ─────────────────────────────

class AgentHandoffResult(BaseModel):
    """The only thing a subgraph returns to its parent.

    A subgraph never jumps to a parent-owned node (no ClarificationNode inside
    a subgraph); it RETURNs this envelope and lets the Main Graph route.
    """

    status: Literal["COMPLETED", "NEEDS_CLARIFICATION", "PROTOCOL_ERROR"]
    clarification: ClarificationRequest | None = None
    trace_summary: dict[str, Any] | None = None


# ── Research → Stylist evidence contract (frozen #6) ───────────────────────

class EvidenceSource(_LenientNulls):
    kind: str = ""  # web | weather | knowledge | skill
    title: str = ""
    url: str = ""
    snippet: str = ""


class EventFact(_LenientNulls):
    name: str = ""
    description: str = ""


class VenueFact(_LenientNulls):
    name: str = ""
    location: str = ""
    indoor: bool | None = None


class EventTiming(_LenientNulls):
    date: str = ""
    time: str = ""


class WeatherFact(_LenientNulls):
    location: str = ""
    temperature_c: str = ""
    condition: str = ""


class ResearchEvidence(BaseModel):
    """The formal Research → Stylist handoff (frozen #6).

    ``uncertainties`` is mandatory-spirited: Research must say plainly when it
    found no official dress code / no weather, so Stylist never over-infers.
    """

    event: EventFact | None = None
    venue: VenueFact | None = None
    timing: EventTiming | None = None
    weather: WeatherFact | None = None
    dress_context: list[str] = Field(default_factory=list)
    practical_requirements: list[str] = Field(default_factory=list)
    restrictions: list[str] = Field(default_factory=list)
    theme_elements: list[str] = Field(default_factory=list)
    sources: list[EvidenceSource] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)


class RawEvidence(BaseModel):
    """One raw evidence record held in the Research subgraph's private state."""

    source: EvidenceSource = Field(default_factory=EvidenceSource)
    content: str | dict[str, Any] = ""


class ToolObservation(BaseModel):
    """One raw tool observation held in the Research subgraph's private state."""

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    observation: str | dict[str, Any] = ""


# ── Subgraph-private / Main state shapes ────────────────────────────────────

class ResearchState(TypedDict):
    """Research subgraph private state — never enters the Main State (frozen #18)."""

    messages: list[dict[str, Any]]  # agent trajectory (isolated)
    goal: str
    raw_evidence: list[RawEvidence]  # RawEvidenceBuffer: synthesizer input
    tool_observations: list[ToolObservation]
    trace: list[dict[str, Any]]
    step_count: int


class StyleForgeState(TypedDict, total=False):
    """Main Execution State — all serializable; Runtime Dependencies stay out.

    Only cross-agent products live here; each agent's messages live in its
    subgraph private state (frozen #9).
    """

    user_id: str
    thread_id: str
    request: str
    task_type: str  # authoritative route selected by MultiTaskWorkflow
    task_spec: dict[str, Any]  # immutable router-owned snapshot, never agent-owned
    interaction: InteractionContext

    goal: str
    plan: PlanState | None
    current_agent: str
    status: str

    environment_facts: Any  # EnvironmentFacts (runtime-shaped, kept for assembler)
    user_intent: UserIntent | None  # compatibility projection of TaskSpec
    require_user_intent: bool  # workflow requests require one non-empty LLM interpretation
    semantic_required_slots: list[str]  # user-owned requirements from the semantic router
    semantic_slot_choices: list[dict[str, Any]]
    semantic_preserve_slots: list[str]
    semantic_target_slots: list[str]
    semantic_item_constraints: list[dict[str, Any]]
    semantic_fit_goals: list[dict[str, Any]]
    semantic_preflight_issues: list[str]
    preflight_infeasible_reason: str  # physical preflight, evaluated after LLM semantics
    infeasible_reason: str  # preserve terminal insufficiency for output mapping
    auto_submit_after_modify: bool  # fast modify path: tool success enters the gates
    route_needs_clarification: bool  # semantic router found a user-owned critical gap
    route_clarification_question: str  # LLM-authored question for that gap
    thread_context: dict[str, Any] | None
    recalled_memories: list[Any]
    task_preferences: list[Any]  # legacy role-neutral fallback; raw preferences are resolved per agent
    loaded_skills: list[str]

    # H3a grounding (Context → Search → Materiality → Ask). ``grounding_context``
    # is the GroundingResolver output (model_dump(mode="json")); the two-state
    # grounding_attempted / grounding_resolved list tracks what the Research
    # subgraph actually verified (缺口 3/4) — attempted ≠ resolved.
    grounding_context: Any  # GroundingContext dict (json-safe)
    raw_preferences: list[Any]  # normalized memory_profile for PreferenceRetriever
    grounding_attempted_kinds: list[str]
    grounding_resolved_kinds: list[str]

    # Extension task products (STYLE_ADVICE / ITEM_ADVICE / WARDROBE_*). The
    # deterministic facts are pre-computed by the execute side (Runtime deps live
    # there, never in state) and consumed by both the Extension agent and its
    # closing node; the closing node ships the finalized task result through
    # ``extension_result`` so the Main Graph can end without an outfit chain.
    extension_facts: Any  # Agent1TaskOutput.model_dump(mode="json") (deterministic)
    extension_result: Any  # {task_type, status, summary, result} — task contract dict
    extension_validation_failures: list[str]  # safe closing-boundary diagnostics

    research_evidence: ResearchEvidence | None
    base_draft: Any  # OutfitDraft: recommend=empty base, modify=original snapshot
    working_draft: Any  # current candidate in progress

    candidates: list[Any]  # StageCandidate entries (status=STAGED + run_id)
    batch_candidates: list[Any]  # bounded full-fact slate for Batch Critic
    batch_drafts: list[Any]  # independent drafts emitted by one batched tool turn
    batch_candidate_mode: bool  # modify_outfit starts each call from base_draft
    batch_recommendation: bool  # optimized multi-candidate path was used
    batch_rounds: int  # Stylist/Environment/Critic rounds consumed
    pending_tool_calls: list[Any]

    # Subgraph → parent envelope and bounded validation bookkeeping.
    run_id: str  # idempotency key for StageCandidate / PersistCandidates
    handoff_result: AgentHandoffResult | None  # frozen #20: subgraph product
    gate_feedback: str | None  # last Env/Critic feedback for the next candidate
    critic_result: Any  # ReviewResult from the Main-Graph Critic node
    critic_assessment: dict[str, Any]
    critic_diagnostics: list[dict[str, Any]]
    critic_evidence_summary: str
    reviewed_candidate: dict[str, Any] | None
    revision_baseline: dict[str, Any] | None
    revision_terminal: bool
    revision_failure: str
    candidate_revision: dict[str, Any]
    revision_budget_exhausted: bool
    environment_valid: bool
    intent_constraint_failed: bool
    intent_constraint_issues: list[str]
    candidate_retries: int  # consecutive Critic rejections for the CURRENT candidate
    # One revision may replace the reviewed checkpoint only after comparison.
    degraded_accept: bool  # last Critic reject was force-accepted by the budget
    candidate_recovered: bool  # grounded fallback after an empty protocol failure
    candidate_recovery_attempted: bool
    candidate_recovery_issues: list[str]
    # (stage_candidate marks the entry DEGRADED_ACCEPTED, never a fabricated PASS)
    enough_candidates: bool  # goal_gate: len(candidates) >= target_candidates
    clarification_question: str | None  # ClarificationNode output (frozen #16)

    step_count: int
    llm_call_count: int
    token_usage: int
    protocol_error_count: int  # AGENT_PROTOCOL_ERROR hard cap (frozen #21)

    trace_summaries: list[dict[str, Any]]
