"""Research subgraph: gather external facts, then stop (frozen #6/#18).

Owns the Research working trajectory privately. It loops ``research_agent ↔
tool_step`` until the Agent signals RESEARCH_COMPLETE (or NEED_USER), then a
fixed Evidence Synthesizer node turns the private RawEvidenceBuffer into one
structured ``ResearchEvidence`` (frozen #6 — uncertainties mandatory-spirited),
which crosses to the parent as the only product. The raw buffer, tool
observations and trace stay inside (frozen #18): the parent receives
``research_evidence`` + the envelope, nothing else.

Shared channels (goal / plan / thread_context / …) pass across the boundary;
the private ``trajectory_*`` names are namespaced so they can never collide
with the parent's counters (same bug class as the Stylist, frozen #9/#21).
The Synthesizer is a *node inside this subgraph*, not a Main-Graph node — it
has no tools and never continues research (frozen #22).
"""

from __future__ import annotations

import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from styleforge.agentic.agentic_contract import (
    AgentHandoffResult,
    ResearchDecision,
    ResearchEvidence,
)
from styleforge.agentic.agents.research.synthesize import make_evidence_synthesizer
from styleforge.agentic.context.grounding import grounding_progress_for_tool, required_searchable_kinds
from styleforge.agentic.runtime.agent_runtime import AgentRuntime, ContextLimitError
from styleforge.agentic.task_spec import intent_update as canonical_intent_update

# Research is bounded: one turn may batch independent native tool calls, so
# four executions cover skill + web + weather + local knowledge without a long
# model/tool ping-pong. Missing facts become explicit uncertainties.
MAX_RESEARCH_STEPS = 4

# tool name → EvidenceSource.kind (frozen #6 source taxonomy).
_TOOL_KIND = {
    "search_web": "web",
    "get_weather": "weather",
    "search_knowledge": "knowledge",
    "load_skill": "skill",
}


class ResearchState(TypedDict, total=False):
    """Subgraph state. Shared channels flow to/from the Main Graph; the private
    trajectory (raw_evidence / tool_observations / trace / counters / flags)
    stays inside and is dropped on RETURN."""

    # context sources (input from the Main Graph, read-only inside the subgraph)
    request: str
    goal: str
    user_intent: Any
    task_spec: dict[str, Any]
    task_preferences: list[Any]
    raw_preferences: list[Any]
    semantic_required_slots: list[str]
    semantic_slot_choices: list[dict[str, Any]]
    semantic_preserve_slots: list[str]
    semantic_item_constraints: list[dict[str, Any]]
    semantic_fit_goals: list[dict[str, Any]]
    plan: Any
    thread_context: dict | None
    recalled_memories: list[Any]
    loaded_skills: list[str]
    interaction: Any
    # H3a-5 grounding contract — shared channels crossing to/from the Main
    # Graph: the resolver's decision enters, the attempted/resolved progress
    # returns (the AgentRuntime SEARCH_FIRST gate reads them on the next turn).
    grounding_context: dict | None
    grounding_attempted_kinds: list[str]
    grounding_resolved_kinds: list[str]
    # private trajectory — never returned to the parent (frozen #18)
    raw_evidence: list[dict[str, Any]]  # RawEvidenceBuffer, synthesizer input
    tool_observations: list[dict[str, Any]]
    trace: list[dict[str, Any]]
    trajectory_step_count: int
    trajectory_protocol_errors: int
    pending_tools: list[dict[str, Any]]
    trajectory_done: bool  # finished this run — private, never the shared envelope
    trajectory_synthesize: bool  # RESEARCH_COMPLETE → run the closing node
    # products shared with the parent (frozen #6/#20)
    handoff_result: AgentHandoffResult | None
    research_evidence: ResearchEvidence | None


def _event_tools(state: ResearchState, available: set[str]) -> list[dict[str, Any]]:
    """Resolve dated destinations and named public events within the tool allow-list."""
    text = state.get("request") or ""
    fan = "fan_support_outfit" in (state.get("loaded_skills") or []) and re.search(r"演唱会|粉丝见面会|应援|握手会", text)
    grounding = state.get("grounding_context") or {}
    if grounding.get("decision") != "ready" or grounding.get("missing"):
        return []
    tools = []
    def add(name, **arguments):
        if name in available:
            tools.append({"name": name, "arguments": arguments})
    if fan:
        add("load_skill", skill_name="fan_support_outfit")
    if fan and not re.search(r"(?:别|不要|不用|禁止).{0,5}(?:查|搜|用).{0,4}知识库", text):
        add("search_knowledge", query="演唱会应援穿搭 场内外叠穿 久站", kind="style")
    if re.search(r"(?:别|不要|不用|禁止|无需).{0,6}(?:查|搜|联网|网络)|离线|仅用本地", text):
        return tools
    city = grounding.get("destination_city") or ""
    day = grounding.get("explicit_date") or ""
    activity = (grounding.get("activity") or "").removeprefix("观看《").removesuffix("》")
    event = next((word for word in ("演唱会", "粉丝见面会", "握手会") if word in text), "")
    if event and activity and activity + event in text and city and city in text:
        add("search_web", query=f"{activity}{event} {city} {day}".strip())
    elif city and city in text and day:
        title = re.search(r"《[^《》\n]{1,32}》",text)
        event_text = re.sub(
            rf"\d{{1,2}}月\d{{1,2}}[日号](?:上午|下午|晚上|晚)?(?:那场|去|在)?(?:{re.escape(city)})?(?:的|看|参加|逛)?",
            " ", text,
        )
        public = re.search(r"[\u4e00-\u9fffA-Za-z]{1,8}(?:音乐节|动漫展|摄影展|演唱会|乐队专场|读书会|开发者大会|设计展|器物展)",event_text)
        named = re.search(r"\b(?:[A-Z][A-Za-z.’'-]* +){1,5}(?:Ball|Awards|Social|Gala|Festival)\b", text)
        target = title or named or public
        if target:
            add("search_web",query=f"{target.group()} {city} {day}")
    if city and city in text and day:
        add("get_weather", location=city, date_expression=day)
    return tools


def build_research_subgraph(runtime: AgentRuntime):
    """Compile the Research subgraph over one AgentRuntime."""

    synthesize_node = make_evidence_synthesizer(runtime)

    def _envelope(status: str, trace: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
        return {
            "handoff_result": AgentHandoffResult(
                status=status,
                trace_summary=_trace_summary(trace),
                **extra,
            ),
            "trajectory_done": True,
        }

    def research_agent(state: ResearchState) -> dict[str, Any]:
        if not state.get("trajectory_step_count") and not state.get("tool_observations"):
            allowed = {tool.name for tool in runtime.registry.runtime_available("research", runtime.runtime_capabilities)}
            planned = _event_tools(state, allowed)
            if planned:
                return {"pending_tools": planned}
        if state.get("trajectory_step_count", 0) >= MAX_RESEARCH_STEPS:
            grounding = state.get("grounding_context") or {}
            if grounding.get("decision") == "search_first":
                required = required_searchable_kinds(grounding.get("missing"), runtime.runtime_capabilities)
                if not required <= set(state.get("grounding_attempted_kinds") or []):
                    return _envelope("PROTOCOL_ERROR", state.get("trace", []))
            # Step budget exhausted without the Agent signalling
            # RESEARCH_COMPLETE. Research's product is the evidence already
            # gathered, so a forced closing pass is a legitimate wrap-up — the
            # Synthesizer turns the buffer (including uncertainties) into
            # ResearchEvidence. Never a fabricated decision, never an error.
            return {"trajectory_synthesize": True, "trace": state.get("trace", [])}
        # Frozen #21 hard cap: re-entry after a protocol error is bounded. A
        # real provider can get stuck in a prose streak for a few turns; a valid
        # turn (below) resets the counter, so the budget bounds CONSECUTIVE
        # failures (≤ 5 in a row) — enough for DeepSeek's occasional narration
        # mode to break, never an infinite loop.
        if state.get("trajectory_protocol_errors", 0) > 5:
            return _envelope("PROTOCOL_ERROR", state.get("trace", []))
        try:
            result = runtime.call(
                "research",
                dict(state),
                decision_model=ResearchDecision,
            )
        except ContextLimitError:
            return _envelope("PROTOCOL_ERROR", state.get("trace", []))

        if result.protocol_error is not None:
            if result.error_code == "AGENT_BUDGET_EXHAUSTED":
                return _envelope("PROTOCOL_ERROR", state.get("trace", []))
            # A repeated empty CONTINUE must not consume the styling budget.
            if (
                result.retryable
                and getattr(result.decision, "control", None) == "CONTINUE"
                and result.missing_tool_call
                and state.get("trajectory_protocol_errors", 0) >= 1
            ):
                grounding = state.get("grounding_context") or {}
                required = required_searchable_kinds(
                    grounding.get("missing"), runtime.runtime_capabilities
                )
                attempted = set(state.get("grounding_attempted_kinds") or [])
                if grounding.get("decision") == "search_first" and not required <= attempted:
                    return _envelope("PROTOCOL_ERROR", state.get("trace", []))
                if state.get("raw_evidence") and attempted:
                    return {"trajectory_synthesize": True}
                if grounding.get("decision") == "ready" and not grounding.get("missing"):
                    return {
                        **_envelope("COMPLETED", state.get("trace", [])),
                        "research_evidence": ResearchEvidence(
                            uncertainties=["本轮未取得外部证据，请仅使用已知信息，勿推断天气或活动规则。"]
                        ),
                    }
            return {
                "trajectory_protocol_errors": state.get("trajectory_protocol_errors", 0) + 1,
                "tool_observations": state.get("tool_observations", [])
                + [
                    {
                        "tool": "__protocol__",
                        "observation": result.protocol_error,
                        "error_code": result.error_code,
                        "retryable": result.retryable,
                    }
                ],
            }

        trace = state.get("trace", []) + [result.trace]
        decision: ResearchDecision = result.decision
        intent_update = canonical_intent_update(state, decision.intent)
        # A valid turn resets the protocol-error budget (same reasoning as the
        # Stylist: frozen #21 bounds CONSECUTIVE re-entries, not the lifetime
        # total — a real model can lapse once and still produce a productive run).
        if result.tool_uses:
            # CONTINUE with one or more parallel tool calls — all executed in
            # order, every observation into the private buffer.
            return {
                **intent_update,
                "pending_tools": [
                    {"name": item.name, "arguments": item.arguments} for item in result.tool_uses
                ],
                "trace": trace,
                "trajectory_protocol_errors": 0,
            }

        if decision.control == "NEED_USER":
            return {
                **intent_update,
                "handoff_result": AgentHandoffResult(
                    status="NEEDS_CLARIFICATION",
                    clarification=decision.clarification,
                    trace_summary=_trace_summary(trace),
                ),
                "trace": trace,
                "trajectory_done": True,
                "trajectory_protocol_errors": 0,
            }
        # RESEARCH_COMPLETE — stop researching; the closing node reorganizes
        # whatever the buffer holds into a structured ResearchEvidence.
        return {
            **intent_update,
            "trace": trace,
            "trajectory_synthesize": True,
            "trajectory_protocol_errors": 0,
        }

    def tool_step(state: ResearchState) -> dict[str, Any]:
        remaining = list(state.get("pending_tools") or [])
        pending = remaining.pop(0)
        tool_result = runtime.execute_tool(
            pending["name"],
            pending["arguments"],
            state=dict(state),
            agent="research",
        )
        observation = tool_result.observation
        updates: dict[str, Any] = {
            "tool_observations": state.get("tool_observations", [])
            + [
                {
                    "tool": pending["name"],
                    "observation": observation,
                    "error_code": tool_result.error_code,
                    "retryable": tool_result.retryable,
                }
            ],
            "trajectory_step_count": state.get("trajectory_step_count", 0) + 1,
            "pending_tools": remaining,
        }
        # RawEvidenceBuffer (frozen #18): every tool finding lands here for the
        # Synthesizer — carrying its source kind for provenance.
        kind = _TOOL_KIND.get(pending["name"], "")
        if kind:
            updates["raw_evidence"] = state.get("raw_evidence", []) + [
                {
                    "source": {"kind": kind, "title": "", "url": "", "snippet": ""},
                    "content": observation,
                }
            ]
        # H3a-5 two-state grounding progress: only a *successful* execution
        # counts as attempted (a failed tool never does); resolved = the result
        # actually carries fillable facts. Checked-but-empty → attempted only →
        # the SEARCH_FIRST gate passes and the Synthesizer records uncertainties.
        if tool_result.status == "ok":
            attempted, resolved = grounding_progress_for_tool(
                pending["name"], pending["arguments"], str(observation)
            )
            if attempted:
                updates["grounding_attempted_kinds"] = sorted(
                    set(state.get("grounding_attempted_kinds") or []) | attempted
                )
                updates["grounding_resolved_kinds"] = sorted(
                    set(state.get("grounding_resolved_kinds") or []) | resolved
                )
        updates.update(tool_result.state_updates or {})
        return updates

    def synthesize(state: ResearchState) -> dict[str, Any]:
        product = synthesize_node(state)
        return {
            **product,
            "handoff_result": AgentHandoffResult(
                status="COMPLETED",
                trace_summary=_trace_summary(state.get("trace", [])),
            ),
            "trajectory_done": True,
        }

    def _route(state: ResearchState) -> str:
        if state.get("trajectory_done"):
            return END
        if state.get("trajectory_synthesize"):
            return "synthesize"
        if state.get("pending_tools"):
            return "tool_step"
        return "research_agent"  # protocol-error re-entry with an appended observation

    builder = StateGraph(ResearchState)
    builder.add_node("research_agent", research_agent)
    builder.add_node("tool_step", tool_step)
    builder.add_node("synthesize", synthesize)
    builder.add_edge(START, "research_agent")
    builder.add_conditional_edges(
        "research_agent",
        _route,
        {
            "tool_step": "tool_step",
            "research_agent": "research_agent",
            "synthesize": "synthesize",
            END: END,
        },
    )
    # A single Research decision may batch several independent tool calls.
    # Drain that batch before asking the model to decide again; returning to
    # ``research_agent`` after every individual tool used to consume the whole
    # request budget and could leave the Stylist/Critic without a model call.
    builder.add_conditional_edges(
        "tool_step",
        lambda state: "tool_step" if state.get("pending_tools") else "research_agent",
        {
            "tool_step": "tool_step",
            "research_agent": "research_agent",
        },
    )
    builder.add_edge("synthesize", END)
    return builder.compile()


def _trace_summary(trace: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "agent": "research",
        "turns": len(trace),
        "decisions": [t.get("decision_summary", "") for t in trace[-3:]],
    }
