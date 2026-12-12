from __future__ import annotations

import copy
from dataclasses import replace

import pytest

from evals.benchmark_v1.case_validator import CaseValidationError, CaseValidator
from evals.benchmark_v1.fact_binder import FactBindingError
from evals.benchmark_v1.scenario_builder import (
    BuiltScenario,
    ScenarioBlueprint,
    ScenarioBuilder,
)
from evals.benchmark_v1.state_fixtures import StateFixtureRegistry


MUST = (
    {
        "code": "owned_items_only",
        "description": "Every recommended item belongs to the frozen wardrobe.",
        "grader": "code",
        "severity": "hard",
    },
)
MUST_NOT = (
    {
        "code": "no_unowned_item",
        "description": "Do not introduce an item outside the frozen wardrobe.",
        "grader": "code",
        "severity": "hard",
    },
)
STATE_DELTA = {
    "wardrobe": "unchanged",
    "long_term_preferences": "unchanged",
    "session_state": "changed_as_declared",
    "task_artifacts": "created",
}


def _blueprint(**overrides: object) -> ScenarioBlueprint:
    values: dict[str, object] = {
        "case_id": "P1-R001",
        "task_type": "outfit_recommend",
        "split": "development",
        "interaction_type": "single_turn",
        "dialogue_pattern": "direct_instruction",
        "complexity": "simple",
        "scenario_family_id": "commute-client-meeting",
        "goal": "为客户会议选择适合久站的通勤搭配",
        "initial_user_message": "明天见客户，要站两小时，给我三套不累脚的通勤搭配。",
        "wardrobe_fixture": "commute",
        "state_fixture_id": "empty_session",
        "fact_references": (
            "wardrobe_item:white_shirt",
            "wardrobe_item:black_trousers",
            "wardrobe_item:black_loafers",
        ),
        "must": MUST,
        "must_not": MUST_NOT,
        "expected_state_delta": STATE_DELTA,
        "allowed_outcomes": ("completed",),
        "quality_dimensions": ("scenario_fit", "wearability"),
        "created_at": "2026-11-15T09:00:00+08:00",
        "known_facts": ("需要连续站立两小时",),
        "allowed_capabilities": ("wardrobe_search",),
        "max_tool_calls": 2,
    }
    values.update(overrides)
    return ScenarioBlueprint(**values)


def test_builder_binds_real_fixture_facts_and_validates() -> None:
    built = ScenarioBuilder().build(_blueprint())

    CaseValidator().validate(built)

    assert built.case["output_contract"] == {
        "output_kind": "outfit_candidates",
        "required_candidate_count": 3,
        "three_outfit_metrics_applicable": True,
    }
    assert built.case["evaluation"]["task_quality_metrics"] == [
        "three_outfit_coverage",
        "candidate_success_at_3",
        "slate_success_at_3",
        "mean_at_3",
        "diversity_at_3",
    ]
    assert {
        fact["payload"]["item_key"] for fact in built.evidence_bundle["facts"]
    } == {"white_shirt", "black_trousers", "black_loafers"}


def test_fact_binder_rejects_unknown_wardrobe_item() -> None:
    with pytest.raises(FactBindingError, match="has no item"):
        ScenarioBuilder().build(
            _blueprint(fact_references=("wardrobe_item:invented_jacket",))
        )


def test_external_facts_require_provenance_and_build_deterministically() -> None:
    blueprint = _blueprint(
        case_id="P1-R005",
        fact_references=(
            "wardrobe_item:rain_boots",
            "external_fact:weather_shanghai_20261116",
        ),
        wardrobe_fixture="rain",
    )
    external_fact = {
        "fact_id": "weather_shanghai_20261116",
        "source": "frozen_weather_fixture",
        "observed_at": "2026-11-15T09:00:00+08:00",
        "payload": {"condition": "rain", "temperature_c": 12},
    }
    builder = ScenarioBuilder()

    first = builder.build(blueprint, external_facts=(external_fact,))
    second = builder.build(blueprint, external_facts=(external_fact,))

    CaseValidator().validate(first)
    assert first.case == second.case
    assert first.closet_snapshot == second.closet_snapshot
    assert first.evidence_bundle == second.evidence_bundle

    with pytest.raises(FactBindingError, match="Missing external fact"):
        builder.build(blueprint)


def test_item_advice_only_enables_at_3_metrics_when_three_are_required() -> None:
    base = _blueprint(
        case_id="P1-I001",
        task_type="item_advice",
        initial_user_message="围绕这件白衬衫给我一套通勤造型。",
        required_candidate_count=1,
        anchor_item_key="white_shirt",
    )
    one = ScenarioBuilder().build(base)
    three = ScenarioBuilder().build(
        replace(base, case_id="P1-I002", required_candidate_count=3)
    )

    CaseValidator().validate_many((one, three))

    assert one.case["evaluation"]["task_quality_metrics"] == [
        "anchor_preservation",
        "complete_outfit_coverage",
    ]
    assert one.case["output_contract"]["three_outfit_metrics_applicable"] is False
    assert "candidate_success_at_3" in three.case["evaluation"]["task_quality_metrics"]
    assert three.case["output_contract"]["three_outfit_metrics_applicable"] is True


def test_business_resume_uses_semantic_checkpoint_and_recovery_oracle() -> None:
    built = ScenarioBuilder().build(
        _blueprint(
            case_id="P1-R002",
            interaction_type="business_resume",
            dialogue_pattern="execution_interruption_and_resume",
            state_fixture_id="resume_after_evidence",
            resume_user_message="继续刚才的搭配，不要重新改需求。",
        )
    )

    CaseValidator().validate(built)

    assert (
        built.case["conversation"]["interrupt_after_semantic_checkpoint"]
        == "evidence_bundle_persisted"
    )
    assert built.case["oracle"]["recovery"]["common_business_assertions"]


def test_validator_rejects_tampered_wardrobe_evidence() -> None:
    built = ScenarioBuilder().build(_blueprint())
    evidence = copy.deepcopy(built.evidence_bundle)
    evidence["facts"][0]["payload"]["color"] = "invented-purple"
    tampered = BuiltScenario(
        case=copy.deepcopy(built.case),
        closet_snapshot=copy.deepcopy(built.closet_snapshot),
        evidence_bundle=evidence,
        state_fixture=copy.deepcopy(built.state_fixture),
    )

    with pytest.raises(CaseValidationError, match="evidence bundle content hash mismatch"):
        CaseValidator().validate(tampered)


def test_validator_rejects_scenario_family_split_leakage() -> None:
    builder = ScenarioBuilder()
    development = builder.build(_blueprint())
    locked = builder.build(
        _blueprint(case_id="P1-R003", split="locked_test")
    )

    with pytest.raises(CaseValidationError, match="leaks across splits"):
        CaseValidator().validate_many((development, locked))


def test_distribution_validator_uses_explicit_pilot_contract() -> None:
    built = ScenarioBuilder().build(_blueprint())

    CaseValidator().validate_distribution(
        (built,),
        task_counts={"outfit_recommend": 1},
        interaction_counts={"single_turn": 1},
        complexity_counts={"simple": 1},
        split_counts={"development": 1},
    )

    with pytest.raises(CaseValidationError, match="task distribution differs"):
        CaseValidator().validate_distribution(
            (built,),
            task_counts={"item_advice": 1},
            interaction_counts={"single_turn": 1},
            complexity_counts={"simple": 1},
            split_counts={"development": 1},
        )


def test_state_fixture_registry_rejects_wrong_interaction_type() -> None:
    with pytest.raises(ValueError, match="does not support"):
        StateFixtureRegistry().materialize(
            "resume_after_constraints",
            case_id="P1-R004",
            task_type="outfit_recommend",
            interaction_type="single_turn",
        )
