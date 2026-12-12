"""ContextVisibilityPolicy: which context sources an agent may see (frozen #15).

This is the answer to "what can THIS agent look at" — a pure matrix, no I/O.
The ContextAssembler runs it *before every Model Call* (not at a fixed Main
Graph node), so freshly-produced ResearchEvidence / staged candidates / critic
feedback are re-assembled into the next call.

    Research              research goal / plan / prior evidence / thread /
                          memories — never the Stylist trajectory.
    Stylist               request / plan / environment facts /
                          wardrobe / evidence / drafts / staged candidates /
                          memories — never raw Tavily pages.
    Critic                request / evidence / staged candidates / the draft
                          under review — never the Stylist tool trajectory.
    research_synthesizer  research goal + raw evidence only; its subgraph
                          feeds those directly.

Agent *messages* are never shared through this policy — each agent's
trajectory lives in its subgraph private state (frozen #9).
"""

from __future__ import annotations

from dataclasses import dataclass

from styleforge.agentic.tools.local_tools import (
    AGENT_CRITIC,
    AGENT_CRITIC_BATCH,
    AGENT_EXTENSION,
    AGENT_RESEARCH,
    AGENT_RESEARCH_SYNTHESIZER,
    AGENT_STYLIST,
    AGENT_STYLIST_BATCH,
)


@dataclass(frozen=True, slots=True)
class AgentContextView:
    """A boolean mask over the dynamic context sources the assembler may read.

    Each flag gates exactly one section the PromptAssembler renders into the
    C/D layers. Everything an agent should not see stays unset — the assembler
    never even reads it from state.
    """

    user_request: bool = False
    task_type: bool = False
    goal: bool = False  # split from user_request: a fixed node may need the goal but not the raw request
    plan: bool = False
    environment_facts: bool = False
    user_intent: bool = False
    wardrobe: bool = False
    research_evidence: bool = False
    raw_evidence: bool = False  # the Research subgraph's private RawEvidenceBuffer
    extension_facts: bool = False  # execute-side precomputed deterministic facts (Agent1)
    candidates: bool = False
    drafts: bool = False
    thread_context: bool = False
    memories: bool = False
    grounding: bool = False  # H3a: the deterministic grounding context (独立 C 层 section)
    trajectory: bool = False  # an agent's OWN recent tool observations (frozen #9)
    gate_feedback: bool = False  # last Env/Critic feedback for the next candidate
    batch_candidates: bool = False  # bounded candidate set for one batched review
    batch_revision_context: bool = False  # attempted sets, visible only to the batch generator
    product_evidence: bool = False  # verified requirement-to-item mapping

    def enabled(self, source: str) -> bool:
        return bool(getattr(self, source, False))


_VIEWS: dict[str, AgentContextView] = {
    AGENT_RESEARCH: AgentContextView(
        user_request=True,
        user_intent=True,
        plan=True,
        research_evidence=True,
        thread_context=True,
        memories=True,
        grounding=True,  # H3a: search-before-ask — the research agent needs it
        trajectory=True,  # its own tool observations while researching
    ),
    AGENT_STYLIST: AgentContextView(
        user_request=True,
        plan=True,
        environment_facts=True,
        user_intent=True,
        wardrobe=True,
        research_evidence=True,
        candidates=True,
        drafts=True,
        thread_context=True,
        memories=True,
        grounding=True,  # H3a: date/city/season basis for outfit inference
        trajectory=True,  # its own ReAct loop observations
        gate_feedback=True,  # last Env/Critic feedback to replan on
    ),
    AGENT_STYLIST_BATCH: AgentContextView(
        user_request=True,
        environment_facts=True,
        user_intent=True,
        research_evidence=True,
        candidates=True,
        drafts=True,
        thread_context=True,
        memories=True,
        grounding=True,
        gate_feedback=True,
        batch_revision_context=True,
        product_evidence=True,
    ),
    AGENT_CRITIC: AgentContextView(
        user_request=True,
        memories=True,
        grounding=True,
        user_intent=False,
        research_evidence=True,
        batch_candidates=True,
    ),
    AGENT_CRITIC_BATCH: AgentContextView(
        user_request=True,
        memories=True,
        grounding=True,
        # A Stylist-authored intent may contain its own design suggestions.
        # Numeric review must not promote those into user requirements.
        user_intent=False,
        research_evidence=True,
        batch_candidates=True,
    ),
    # Evidence Synthesizer: a fixed node (frozen #22), fed only its subgraph's
    # research goal + raw evidence buffer + tool observations. It never sees the
    # wardrobe, the Stylist trajectory or unrelated memory — and it has no tools
    # (frozen #6/#18: it only reorganizes what already exists).
    AGENT_RESEARCH_SYNTHESIZER: AgentContextView(
        goal=True,
        raw_evidence=True,
        trajectory=True,  # the Research subgraph's own tool observations
    ),
    # Extension: the deterministic facts layer is its anchor input (analyze
    # results for the task_type), plus the wardrobe/knowledge/search tooling and
    # layered preferences. It never sees drafts/staged candidates — no outfit
    # product, no verification chain.
    AGENT_EXTENSION: AgentContextView(
        user_request=True,
        user_intent=True,
        plan=True,
        environment_facts=True,
        wardrobe=True,
        extension_facts=True,
        thread_context=True,
        memories=True,
        grounding=True,  # H3a: date/city/season basis for style analysis
        trajectory=True,  # its own ReAct loop observations
    ),
}


class ContextVisibilityPolicy:
    """Stateless policy: ``view_for(agent)`` returns the frozen view matrix."""

    def view_for(self, agent: str) -> AgentContextView:
        try:
            return _VIEWS[agent]
        except KeyError as error:
            raise ValueError(f"no context view for agent: {agent}") from error
