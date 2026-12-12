from __future__ import annotations

import json
from pathlib import Path

from evals.cases.build_p_outfit_current_v2 import build_protocol
from evals.quality_benchmark import load_quality_cases
from evals.wardrobe_fixtures import P_OUTFIT_ALL_FIXTURE_NAME, load_fixture


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "evals" / "cases" / "p_outfit.json"


def test_p_outfit_all_fixture_is_frozen_union() -> None:
    fixture = load_fixture(P_OUTFIT_ALL_FIXTURE_NAME)

    assert fixture.name == P_OUTFIT_ALL_FIXTURE_NAME
    assert len(fixture.items) == 570
    assert len(fixture.item_ids) == len(set(fixture.item_ids))
    assert all(item.source == "polyvore" for item in fixture.items)


def test_current_protocol_preserves_original_contract(tmp_path: Path) -> None:
    protocol = build_protocol(SOURCE)
    output = tmp_path / "p_outfit_current_v2.json"
    output.write_text(json.dumps(protocol, ensure_ascii=False), encoding="utf-8")

    cases = load_quality_cases(output)

    assert len(cases) == 100
    assert cases[0].case_id == "poutfit-0001"
    assert cases[-1].case_id == "poutfit-0100"
    assert {case.fixture for case in cases} == {P_OUTFIT_ALL_FIXTURE_NAME}
    assert {case.min_judge_overall for case in cases} == {60.0}
    assert all(case.requested_task_type == "outfit_recommend" for case in cases)
    assert all(
        case.required_slot_alternatives
        == (("top", "bottom", "footwear"), ("one_piece", "footwear"))
        for case in cases
    )
