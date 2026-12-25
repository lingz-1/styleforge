"""StyleForgeHarness: the assembled Multi-Agent Harness.

One object owns the harness wiring:
    CapabilityRegistry(+ local tools) → AgentRuntime → bounded Master plan →
    selected specialist subgraphs.

Runtime Dependencies (llm, environment, providers) are captured here — never in
the serializable Execution State. Production uses one bounded Master plan.
"""

from __future__ import annotations

from pathlib import Path
from copy import deepcopy
from typing import Any

from styleforge.agentic.agentic_contract import StyleForgeState
from styleforge.agentic.batch_recommendation import BatchRecommendationRunner, allow_dry_encoding
from styleforge.agentic.context.evidence_store import EvidenceStore
from styleforge.agentic.context.guard import ContextGuard
from styleforge.agentic.context.state_projection import (
    InMemoryObservationArchive,
    StateContextProjector,
    register_state_recovery_tool,
)
from styleforge.agentic.context.visibility import ContextVisibilityPolicy
from styleforge.agentic.agents.extension.graph import build_extension_subgraph
from styleforge.agentic.agents.research.graph import build_research_subgraph
from styleforge.agentic.graph.main import build_direct_styling_graph
from styleforge.agentic.hooks.manager import HookManager
from styleforge.agentic.master_orchestrator import (
    BoundedMasterOrchestrator,
    MasterExecutionPlan,
)
from styleforge.agentic.runtime.agent_runtime import AgentRuntime
from styleforge.agentic.runtime.capability_registry import CapabilityRegistry
from styleforge.agentic.runtime.external_write_approval import ExternalWriteApprovalGate
from styleforge.agentic.tools.local_tools import register_local_tools
from styleforge.agentic.task_spec import task_spec_state

DEFAULT_INSTRUCTIONS_ROOT = (
    Path(__file__).resolve().parent / "instructions"
)


class StyleForgeHarness:
    """The compiled Multi-Agent Harness over one LLM + one Environment."""

    def __init__(
        self,
        *,
        llm: Any,
        environment: Any,
        instructions_root: Path | str = DEFAULT_INSTRUCTIONS_ROOT,
        runtime_capabilities: frozenset[str] = frozenset(),
        approval_gate: ExternalWriteApprovalGate | None = None,
        hooks: HookManager | None = None,
        guard: ContextGuard | None = None,
        visibility: ContextVisibilityPolicy | None = None,
        agent_instruction_versions: dict[str, str] | None = None,
        knowledge_retriever: Any | None = None,
        target_candidates: int = 3,
        # Layered PreferenceRetriever; default None keeps the compact
        # ``recalled_memories`` fallback for direct test/integration callers.
        memory_retriever: Any | None = None,
        max_model_calls: int | None = None,
        max_elapsed_seconds: float | None = None,
        max_single_model_call_seconds: float | None = None,
        # SRCC is opt-in. Defaults preserve the existing tool catalog, prompt
        # rendering and LLM rolling compaction behavior.
        state_aware_context: bool = False,
        observation_archive: Any | None = None,
        outfit_history: Any | None = None,
    ) -> None:
        self.registry = CapabilityRegistry()
        self.environment = environment
        register_local_tools(self.registry, environment, knowledge_retriever=knowledge_retriever)
        self.state_projector: StateContextProjector | None = None
        if state_aware_context:
            self.state_projector = StateContextProjector(
                archive=(
                    observation_archive
                    if observation_archive is not None
                    else InMemoryObservationArchive()
                ),
                outfit_history=outfit_history,
            )
            register_state_recovery_tool(self.registry, self.state_projector)
        self.runtime = AgentRuntime(
            llm=llm,
            registry=self.registry,
            instructions_root=instructions_root,
            runtime_capabilities=runtime_capabilities,
            approval_gate=approval_gate,
            hooks=hooks,
            visibility=visibility,
            guard=guard,
            state_projector=self.state_projector,
            agent_instruction_versions=agent_instruction_versions,
            memory_retriever=memory_retriever,
            max_model_calls=max_model_calls,
            max_elapsed_seconds=max_elapsed_seconds,
            max_single_model_call_seconds=max_single_model_call_seconds,
        )
        self.evidence_store = EvidenceStore()
        if self.runtime.structured_context.mode == "dry_weather":
            self.runtime.structured_context.weather_allowed = lambda request: allow_dry_encoding(
                environment, request
            )
        self.batch_recommendation = BatchRecommendationRunner(self.runtime, environment)
        self.direct_styling_graph = build_direct_styling_graph(
            self.runtime,
            environment=environment,
            target_candidates=target_candidates,
        )
        self.research_graph = build_research_subgraph(self.runtime)
        self.extension_graph = build_extension_subgraph(self.runtime)
        self.master = BoundedMasterOrchestrator(
            direct_styling=self.direct_styling_graph,
            batch_recommendation=self.batch_recommendation,
            research=self.research_graph,
            extension=self.extension_graph,
            evidence_store=self.evidence_store,
        )

    @property
    def model_calls(self) -> int:
        """Total LLM calls this harness has spent across all invokes."""
        return self.runtime.model_calls

    @property
    def llm_usage(self) -> dict[str, Any]:
        """Detailed foreground LLM usage for this harness invocation."""
        return self.runtime.llm_usage

    @property
    def tool_usage(self) -> dict[str, Any]:
        """Detailed foreground native tool usage for this harness invocation."""
        return self.runtime.tool_usage

    @property
    def protocol_usage(self) -> dict[str, Any]:
        """Agent protocol failures observed during this harness invocation."""
        return self.runtime.protocol_usage

    @property
    def state_projection_usage(self) -> dict[str, Any]:
        """Deterministic SRCC projection/recovery counters (opt-in)."""
        return self.runtime.state_projection_usage

    @property
    def structured_context_usage(self) -> list[dict[str, Any]]:
        return list(self.runtime.structured_context.rows)

    def _prepare_state(self, state: StyleForgeState) -> dict[str, Any]:
        prepared = {**state, **task_spec_state(state.get("task_spec"))}
        if "loaded_skills" not in prepared:
            skills_root = getattr(self.environment, "skills_root", None)
            tasks_root = Path(skills_root) / "tasks" if skills_root is not None else None
            prepared["loaded_skills"] = (
                sorted(
                    path.parent.name
                    for path in tasks_root.glob("*/SKILL.md")
                    if path.is_file()
                )
                if tasks_root is not None and tasks_root.is_dir()
                else []
            )
        if "raw_preferences" in prepared:
            # Freeze the source rows once for request consistency. Agents still
            # derive different visible subsets from this immutable snapshot.
            prepared["raw_preferences"] = deepcopy(list(prepared["raw_preferences"] or []))
            legacy_view = "task_preferences" in prepared or "recalled_memories" in prepared
            if legacy_view and self.runtime.assembler.memory_retriever is not None:
                # A legacy projection must not supersede an empty filtered view.
                prepared.pop("task_preferences", None)
                prepared.pop("recalled_memories", None)
        if "task_preferences" not in prepared and "raw_preferences" not in prepared:
            # Legacy callers may only provide recalled_memories. With a raw
            # snapshot, ContextAssembler must derive a fresh role-specific view
            # for every agent instead of freezing a Stylist-shaped list here.
            prepared["task_preferences"] = list(prepared.get("recalled_memories") or [])
        return prepared

    def invoke_direct_styling(self, state: StyleForgeState) -> dict[str, Any]:
        """Run the current Stylist/Critic subgraph without alternate orchestration."""
        return self.direct_styling_graph.invoke(self._prepare_state(state))

    def invoke_master(
        self,
        state: StyleForgeState,
        *,
        plan: MasterExecutionPlan,
    ) -> dict[str, Any]:
        """Run one audited, bounded main-agent plan."""

        return self.master.invoke(self._prepare_state(state), plan)

    def invoke_batch_recommend(
        self,
        state: StyleForgeState,
        *,
        target_candidates: int,
    ) -> dict[str, Any] | None:
        """Run the bounded multi-candidate tool/critic loop."""
        return self.batch_recommendation.invoke(
            self._prepare_state(state), target_candidates=target_candidates
        )
