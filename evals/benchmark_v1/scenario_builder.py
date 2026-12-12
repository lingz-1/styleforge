"""Scenario-driven case construction for StyleForge Benchmark v1.0."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from evals.benchmark_v1.fact_binder import FactBinder
from evals.benchmark_v1.state_fixtures import (
    MaterializedStateFixture,
    StateFixtureRegistry,
)


SPECS = Path(__file__).with_name("specs")
THREE_OUTFIT_METRICS = {
    "three_outfit_coverage",
    "candidate_success_at_3",
    "slate_success_at_3",
    "mean_at_3",
    "diversity_at_3",
}
OUTPUT_KINDS = {
    "outfit_recommend": "outfit_candidates",
    "outfit_modify": "modified_outfit",
    "style_advice": "style_advice",
    "item_advice": "outfit_candidates",
    "wardrobe_compatibility": "compatibility_assessment",
    "wardrobe_gap": "gap_analysis",
}


@dataclass(frozen=True)
class ScenarioBlueprint:
    case_id: str
    task_type: str
    split: str
    interaction_type: str
    dialogue_pattern: str
    complexity: str
    scenario_family_id: str
    goal: str
    initial_user_message: str
    wardrobe_fixture: str
    state_fixture_id: str
    fact_references: tuple[str, ...]
    must: tuple[Mapping[str, Any], ...]
    must_not: tuple[Mapping[str, Any], ...]
    expected_state_delta: Mapping[str, str]
    allowed_outcomes: tuple[str, ...]
    quality_dimensions: tuple[str, ...]
    created_at: str
    dataset_stage: str = "pilot"
    preconditions: tuple[str, ...] = ()
    required_state: tuple[str, ...] = ()
    hidden_intent: str | None = None
    contrast_pair_id: str | None = None
    required_candidate_count: int | None = None
    prior_turns: tuple[Mapping[str, str], ...] = ()
    dialogue_mode: str | None = None
    resume_user_message: str | None = None
    known_facts: tuple[str, ...] = ()
    disclosure_policy: Mapping[str, Any] = field(
        default_factory=lambda: {"default": "on_relevant_question"}
    )
    state_transition_rules: tuple[Mapping[str, Any], ...] = ()
    scripted_transitions: tuple[Mapping[str, Any], ...] = ()
    event_triggers: tuple[Mapping[str, Any], ...] = ()
    termination_rules: tuple[Mapping[str, Any], ...] = field(
        default_factory=lambda: ({"when": "valid_terminal_outcome", "action": "stop"},)
    )
    max_turns: int | None = None
    random_seed: int = 0
    required_operations: tuple[str, ...] = ()
    allowed_capabilities: tuple[str, ...] = ()
    forbidden_capabilities: tuple[str, ...] = ()
    max_tool_calls: int = 0
    side_effect_policy: str = "read_only"
    tool_environment_id: str = "offline_frozen_tools_v1"
    source_type: str = "manual"
    source_refs: tuple[str, ...] = ()
    current_outfit_id: str | None = None
    current_item_keys: tuple[str, ...] = ()
    target_slot: str | None = None
    anchor_item_key: str | None = None
    candidate_fact_reference: str | None = None
    expected_knowledge_ids: tuple[str, ...] = ()
    contrast_knowledge_ids: tuple[str, ...] = ()
    required_style_attributes: tuple[str, ...] = ()
    forbidden_style_attributes: tuple[str, ...] = ()
    acceptable_style_substitutions: tuple[str, ...] = ()


@dataclass(frozen=True)
class BuiltScenario:
    case: dict[str, Any]
    closet_snapshot: dict[str, Any]
    evidence_bundle: dict[str, Any]
    state_fixture: dict[str, Any]


class ScenarioBuilder:
    GENERATOR_VERSION = "styleforge.benchmark-v1.scenario-builder.p1"
    FACT_BINDER_VERSION = "styleforge.benchmark-v1.fact-binder.p1"
    VALIDATOR_VERSION = "styleforge.benchmark-v1.case-validator.p1"

    def __init__(
        self,
        *,
        fact_binder: FactBinder | None = None,
        state_registry: StateFixtureRegistry | None = None,
    ) -> None:
        self.fact_binder = fact_binder or FactBinder()
        self.state_registry = state_registry or StateFixtureRegistry()
        self.taxonomy = self._load_spec("task_taxonomy.json")
        self.interactions = self._load_spec("interaction_matrix.json")
        self.simulator_protocol = self._load_spec("user_simulator_protocol.json")

    @staticmethod
    def _load_spec(name: str) -> dict[str, Any]:
        return json.loads((SPECS / name).read_text(encoding="utf-8"))

    def build(
        self,
        blueprint: ScenarioBlueprint,
        *,
        external_facts: tuple[Mapping[str, Any], ...] = (),
    ) -> BuiltScenario:
        self._validate_blueprint_vocabulary(blueprint)
        output_contract = self._output_contract(blueprint)
        max_turns = self._max_turns(blueprint)
        state = self.state_registry.materialize(
            blueprint.state_fixture_id,
            case_id=blueprint.case_id,
            task_type=blueprint.task_type,
            interaction_type=blueprint.interaction_type,
        )
        self._validate_resume_contract(blueprint, state)
        bound = self.fact_binder.bind(
            blueprint.wardrobe_fixture,
            blueprint.fact_references,
            external_facts=external_facts,
        )
        task_metrics = self._task_metrics(blueprint.task_type, output_contract)
        case = {
            "case_id": blueprint.case_id,
            "dataset_stage": blueprint.dataset_stage,
            "task_type": blueprint.task_type,
            "split": blueprint.split,
            "interaction_type": blueprint.interaction_type,
            "dialogue_pattern": blueprint.dialogue_pattern,
            "complexity": blueprint.complexity,
            "scenario_family_id": blueprint.scenario_family_id,
            "contrast_pair_id": blueprint.contrast_pair_id,
            "scenario": {
                "goal": blueprint.goal,
                "preconditions": list(blueprint.preconditions),
                "required_state": list(blueprint.required_state),
                "hidden_intent": blueprint.hidden_intent,
                "fact_references": list(blueprint.fact_references),
            },
            "conversation": {
                "initial_user_message": blueprint.initial_user_message,
                "prior_turns": [dict(turn) for turn in blueprint.prior_turns],
                "interrupt_after_semantic_checkpoint": state.semantic_checkpoint,
                "resume_user_message": blueprint.resume_user_message,
            },
            "output_contract": output_contract,
            "execution_input": {
                "current_outfit_id": blueprint.current_outfit_id,
                "current_item_keys": list(blueprint.current_item_keys),
                "target_slot": blueprint.target_slot,
                "anchor_item_key": blueprint.anchor_item_key,
                "candidate_fact_reference": blueprint.candidate_fact_reference,
                "max_results": output_contract["required_candidate_count"] or 1,
            },
            "environment": {
                "closet_snapshot_id": bound.closet_snapshot["snapshot_id"],
                "closet_snapshot_sha256": bound.closet_snapshot["sha256"],
                "evidence_bundle_id": bound.evidence_bundle["evidence_bundle_id"],
                "evidence_bundle_sha256": bound.evidence_bundle["sha256"],
                "tool_environment_id": blueprint.tool_environment_id,
                "initial_state_fixture_id": state.fixture_id,
                "initial_state_fixture_sha256": state.sha256,
            },
            "tool_policy": {
                "required_operations": list(blueprint.required_operations),
                "allowed_capabilities": list(blueprint.allowed_capabilities),
                "forbidden_capabilities": list(blueprint.forbidden_capabilities),
                "max_tool_calls": blueprint.max_tool_calls,
                "side_effect_policy": blueprint.side_effect_policy,
            },
            "user_simulator": {
                "user_goal": blueprint.goal,
                "known_facts": list(blueprint.known_facts),
                "disclosure_policy": dict(blueprint.disclosure_policy),
                "state_transition_rules": [
                    dict(rule) for rule in blueprint.state_transition_rules
                ],
                "scripted_transitions": [
                    dict(rule) for rule in blueprint.scripted_transitions
                ],
                "event_triggers": [dict(rule) for rule in blueprint.event_triggers],
                "termination_rules": [
                    dict(rule) for rule in blueprint.termination_rules
                ],
                "max_turns": max_turns,
                "random_seed": blueprint.random_seed,
            },
            "oracle": {
                "must": [copy.deepcopy(dict(assertion)) for assertion in blueprint.must],
                "must_not": [
                    copy.deepcopy(dict(assertion)) for assertion in blueprint.must_not
                ],
                "expected_state_delta": dict(blueprint.expected_state_delta),
                "allowed_outcomes": list(blueprint.allowed_outcomes),
                "quality_dimensions": list(blueprint.quality_dimensions),
                "style_grounding": self._style_grounding_oracle(blueprint),
                "recovery": self._recovery_oracle(blueprint),
            },
            "evaluation": {
                "hard_constraints": True,
                "task_quality_metrics": task_metrics,
                "state_consistency": True,
                "tool_cost": True,
                "latency": True,
            },
            "provenance": {
                "generator_version": self.GENERATOR_VERSION,
                "fact_binder_version": self.FACT_BINDER_VERSION,
                "validator_version": self.VALIDATOR_VERSION,
                "created_at": blueprint.created_at,
                "source_type": blueprint.source_type,
                "source_refs": list(blueprint.source_refs),
            },
            "review_status": "draft",
        }
        if blueprint.dialogue_mode is not None:
            case["conversation"]["dialogue_mode"] = blueprint.dialogue_mode
        return BuiltScenario(
            case=case,
            closet_snapshot=bound.closet_snapshot,
            evidence_bundle=bound.evidence_bundle,
            state_fixture=state.as_artifact(),
        )

    def _validate_blueprint_vocabulary(self, blueprint: ScenarioBlueprint) -> None:
        if blueprint.task_type not in self.taxonomy["tasks"]:
            raise ValueError(f"Unknown task type: {blueprint.task_type}")
        if blueprint.dataset_stage not in {"pilot", "formal"}:
            raise ValueError(f"Unknown dataset stage: {blueprint.dataset_stage}")
        if blueprint.split not in {"development", "calibration_selection", "locked_test"}:
            raise ValueError(f"Unknown split: {blueprint.split}")
        if blueprint.interaction_type not in self.interactions["interaction_types"]:
            raise ValueError(f"Unknown interaction type: {blueprint.interaction_type}")
        if blueprint.dialogue_pattern not in self.interactions["dialogue_patterns"]:
            raise ValueError(f"Unknown dialogue pattern: {blueprint.dialogue_pattern}")
        if blueprint.complexity not in self.taxonomy["complexity_distribution"]:
            raise ValueError(f"Unknown complexity: {blueprint.complexity}")
        style_fields = (
            blueprint.expected_knowledge_ids,
            blueprint.contrast_knowledge_ids,
            blueprint.required_style_attributes,
            blueprint.forbidden_style_attributes,
            blueprint.acceptable_style_substitutions,
        )
        if blueprint.task_type == "style_advice":
            if not blueprint.expected_knowledge_ids:
                raise ValueError("style_advice requires expected_knowledge_ids")
            if not blueprint.required_style_attributes:
                raise ValueError("style_advice requires required_style_attributes")
            if not blueprint.forbidden_style_attributes:
                raise ValueError("style_advice requires forbidden_style_attributes")
        elif any(style_fields):
            raise ValueError("Only style_advice may declare style grounding fields")

    def _output_contract(self, blueprint: ScenarioBlueprint) -> dict[str, Any]:
        count = blueprint.required_candidate_count
        if blueprint.task_type == "outfit_recommend":
            count = 3 if count is None else count
            if count != 3:
                raise ValueError("Every outfit_recommend case must request exactly 3 candidates")
        elif blueprint.task_type == "item_advice":
            count = 1 if count is None else count
            if count not in {1, 2, 3}:
                raise ValueError("item_advice candidate count must be 1, 2, or 3")
        elif count is not None:
            raise ValueError(f"{blueprint.task_type} cannot declare candidate output count")
        return {
            "output_kind": OUTPUT_KINDS[blueprint.task_type],
            "required_candidate_count": count,
            "three_outfit_metrics_applicable": count == 3,
        }

    def _task_metrics(
        self, task_type: str, output_contract: Mapping[str, Any]
    ) -> list[str]:
        metrics = list(self.taxonomy["tasks"][task_type]["quality_metrics"])
        if not output_contract["three_outfit_metrics_applicable"]:
            metrics = [metric for metric in metrics if metric not in THREE_OUTFIT_METRICS]
        return metrics

    def _max_turns(self, blueprint: ScenarioBlueprint) -> int:
        frozen_limit = int(
            self.simulator_protocol["turn_limits"][blueprint.interaction_type]
        )
        value = frozen_limit if blueprint.max_turns is None else blueprint.max_turns
        if value < 1 or value > frozen_limit:
            raise ValueError(
                f"max_turns for {blueprint.interaction_type} must be within 1..{frozen_limit}"
            )
        return value

    @staticmethod
    def _validate_resume_contract(
        blueprint: ScenarioBlueprint, state: MaterializedStateFixture
    ) -> None:
        if blueprint.interaction_type == "business_resume":
            if state.semantic_checkpoint is None:
                raise ValueError("business_resume requires a persisted semantic checkpoint")
            if not blueprint.resume_user_message:
                raise ValueError("business_resume requires a resume user message")
        elif blueprint.resume_user_message is not None:
            raise ValueError("Only business_resume may define a resume user message")

    def _recovery_oracle(self, blueprint: ScenarioBlueprint) -> dict[str, Any] | None:
        if blueprint.interaction_type != "business_resume":
            return None
        assertions = [
            {
                "code": code,
                "description": code.replace("_", " "),
                "grader": "code",
                "severity": "hard",
            }
            for code in self.interactions["recovery_protocol"][
                "common_success_conditions"
            ]
        ]
        return {
            "common_business_assertions": assertions,
            "architecture_probes": {},
        }

    @staticmethod
    def _style_grounding_oracle(
        blueprint: ScenarioBlueprint,
    ) -> dict[str, Any] | None:
        if blueprint.task_type != "style_advice":
            return None
        return {
            "expected_knowledge_ids": list(blueprint.expected_knowledge_ids),
            "contrast_knowledge_ids": list(blueprint.contrast_knowledge_ids),
            "required_attributes": list(blueprint.required_style_attributes),
            "forbidden_attributes": list(blueprint.forbidden_style_attributes),
            "acceptable_substitutions": list(blueprint.acceptable_style_substitutions),
        }
