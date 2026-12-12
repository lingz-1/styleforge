from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from evals.benchmark_v1.pilot import grade_report, run_blind_judge, run_pilot


ROOT = Path(__file__).parents[1] / "evals" / "benchmark_v1" / "formal_natural_v2"


def _load(name: str) -> dict:
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def test_natural_36_is_the_only_active_pilot_default() -> None:
    manifest = (ROOT / "natural_pilot_manifest.json").resolve()
    artifacts = (ROOT / "natural_pilot_artifacts.json").resolve()

    assert run_pilot.MANIFEST.resolve() == manifest
    assert run_pilot.ARTIFACTS.resolve() == artifacts
    assert grade_report.MANIFEST.resolve() == manifest
    assert grade_report.ARTIFACTS.resolve() == artifacts
    assert run_blind_judge.MANIFEST.resolve() == manifest
    assert run_blind_judge.ARTIFACTS.resolve() == artifacts


def test_natural_pilot_has_balanced_task_distribution_and_expected_interactions() -> None:
    manifest = _load("natural_pilot_manifest.json")

    assert manifest["case_count"] == 36
    assert Counter(case["task_type"] for case in manifest["cases"]) == {
        "outfit_recommend": 6,
        "outfit_modify": 6,
        "style_advice": 6,
        "item_advice": 6,
        "wardrobe_compatibility": 6,
        "wardrobe_gap": 6,
    }
    assert Counter(case["interaction_type"] for case in manifest["cases"]) == {
        "single_turn": 11,
        "multi_turn": 14,
        "business_resume": 7,
        "edge_case": 4,
    }


def test_every_case_has_matching_execution_state_and_fixture() -> None:
    manifest = _load("natural_pilot_manifest.json")
    artifacts = _load("natural_pilot_artifacts.json")
    states = artifacts["execution_states"]
    snapshots = {
        snapshot["snapshot_id"]: snapshot
        for snapshot in artifacts["closet_snapshots"]
    }

    assert set(states) == {case["case_id"] for case in manifest["cases"]}
    for case in manifest["cases"]:
        state = states[case["case_id"]]
        snapshot = snapshots[case["environment"]["closet_snapshot_id"]]
        assert snapshot["fixture_name"] == state["fixture_name"]
        assert case["execution_input"]["current_item_keys"] == state["execution_input_patch"]["current_item_keys"]
        assert case["user_simulator"]["scripted_transitions"] == state["scripted_transitions"]


def test_modify_item_and_candidate_state_is_executable() -> None:
    manifest = _load("natural_pilot_manifest.json")
    artifacts = _load("natural_pilot_artifacts.json")
    by_id = {case["case_id"]: case for case in manifest["cases"]}
    states = artifacts["execution_states"]
    evidence = {
        bundle["evidence_bundle_id"]: bundle
        for bundle in artifacts["evidence_bundles"]
    }

    for index in range(1, 7):
        modify = by_id[f"NAT-M{index:02d}"]
        assert modify["execution_input"]["current_outfit_id"]
        assert modify["execution_input"]["current_item_keys"]
        assert modify["execution_input"]["target_slot"]
        assert states[modify["case_id"]]["prior_turns"]

        item = by_id[f"NAT-I{index:02d}"]
        assert item["execution_input"]["anchor_item_key"]

        compatibility = by_id[f"NAT-C{index:02d}"]
        reference = compatibility["execution_input"]["candidate_fact_reference"]
        bundle = evidence[compatibility["environment"]["evidence_bundle_id"]]
        assert reference in bundle["fact_references"]
        assert states[compatibility["case_id"]]["session_context"]["candidate_item"]["ownership"] == "external_candidate_not_wardrobe"


def test_item_multiturn_case_has_one_unambiguous_runtime_anchor() -> None:
    artifacts = _load("natural_pilot_artifacts.json")
    state = artifacts["execution_states"]["NAT-I04"]

    assert state["session_context"]["selected_item_keys"] == ["black_loafers"]
    assert state["execution_input_patch"]["anchor_item_key"] == "black_loafers"


def test_quality_dimensions_are_case_applicable_not_task_wide() -> None:
    manifest = _load("natural_pilot_manifest.json")
    by_id = {case["case_id"]: case for case in manifest["cases"]}

    assert by_id["NAT-I02"]["oracle"]["quality_dimensions"] == [
        "anchor_preservation", "completeness",
    ]
    assert by_id["NAT-C06"]["oracle"]["quality_dimensions"] == [
        "evidence_coverage", "redundancy_calibration",
    ]
