from __future__ import annotations

import json
from pathlib import Path

from evals.benchmark_v1.audit_fixture_capacity import audit
from evals.benchmark_v1.fixture_capacity import audit_candidate_capacity
from evals.benchmark_v1.pilot.frozen_inputs import load_inputs


ROOT = Path(__file__).resolve().parents[1]


def _pilot_inputs():
    manifest = json.loads(
        (ROOT / "evals/benchmark_v1/pilot/pilot_manifest.json").read_text(encoding="utf-8")
    )
    artifacts = json.loads(
        (ROOT / "evals/benchmark_v1/pilot/pilot_artifacts.json").read_text(encoding="utf-8")
    )
    return manifest, artifacts


def test_i02_detects_insufficient_core_diversity() -> None:
    manifest, artifacts = _pilot_inputs()
    case = next(row for row in manifest["cases"] if row["case_id"] == "PILOT-I02")
    snapshot_id = case["environment"]["closet_snapshot_id"]
    snapshot = next(
        row for row in artifacts["closet_snapshots"] if row["snapshot_id"] == snapshot_id
    )

    result = audit_candidate_capacity(case, snapshot)

    assert result.status == "insufficient"
    assert result.target_count == 3
    assert result.core_signature_count == 2
    assert result.item_set_count >= 3
    assert result.issues == ("core_signature_capacity:2/3",)


def test_pilot_capacity_report_is_reproducible_and_names_i02() -> None:
    manifest, artifacts = _pilot_inputs()

    report = audit(manifest, artifacts)

    assert report["case_count"] == 24
    assert report["insufficient_case_ids"] == ["PILOT-I02"]
    assert report["insufficient_case_count"] == 1


def test_intentionally_infeasible_case_is_not_a_fixture_defect() -> None:
    manifest, artifacts = _pilot_inputs()
    case = next(row for row in manifest["cases"] if row["case_id"] == "PILOT-R04")
    snapshot_id = case["environment"]["closet_snapshot_id"]
    snapshot = next(
        row for row in artifacts["closet_snapshots"] if row["snapshot_id"] == snapshot_id
    )

    result = audit_candidate_capacity(case, snapshot)

    assert result.status == "expected_infeasible"
    assert result.core_signature_count == 0
    assert result.issues == ()


def test_v1_1_overlay_fixes_fixture_contracts_without_mutating_v1_0() -> None:
    base_manifest, _ = _pilot_inputs()

    manifest, artifacts = load_inputs(ROOT / "evals/benchmark_v1/pilot_v1_1")
    capacity = audit(manifest, artifacts)

    base_r01 = next(row for row in base_manifest["cases"] if row["case_id"] == "PILOT-R01")
    next_r01 = next(row for row in manifest["cases"] if row["case_id"] == "PILOT-R01")
    assert base_r01["scenario"]["fact_references"] == [
        "wardrobe_snapshot:real_formal_separates",
    ]
    assert next_r01["scenario"]["fact_references"] == [
        "wardrobe_snapshot:real_formal_support_v1_1",
    ]
    r01_snapshot = next(
        row
        for row in artifacts["closet_snapshots"]
        if row["snapshot_id"] == next_r01["environment"]["closet_snapshot_id"]
    )
    support_shoe = next(
        row for row in r01_snapshot["items"] if row["dataset_item_id"] == "195135398"
    )
    assert "performance cushioning" in support_shoe["description"].lower()
    assert "traction and grip" in support_shoe["description"].lower()

    base_i02 = next(row for row in base_manifest["cases"] if row["case_id"] == "PILOT-I02")
    next_i02 = next(row for row in manifest["cases"] if row["case_id"] == "PILOT-I02")
    assert base_i02["scenario"]["fact_references"] == [
        "wardrobe_snapshot:sport",
        "wardrobe_item:sport_tee",
    ]
    assert next_i02["scenario"]["fact_references"] == [
        "wardrobe_snapshot:sport_v1_1",
        "wardrobe_item:sport_tee",
    ]
    snapshot_id = next_i02["environment"]["closet_snapshot_id"]
    snapshot = next(
        row for row in artifacts["closet_snapshots"] if row["snapshot_id"] == snapshot_id
    )
    assert {row["item_key"] for row in snapshot["items"]} >= {
        "sport_shorts", "blue_jeans", "sport_trainers", "white_sneakers",
    }
    assert capacity["insufficient_case_count"] == 0
