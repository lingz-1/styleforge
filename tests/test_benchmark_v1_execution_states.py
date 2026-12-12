from __future__ import annotations

import json
from pathlib import Path

from evals.benchmark_v1.pilot.api_runtime import ApiPilotExecutor
from evals.wardrobe_fixtures import fixture_item_id


ROOT = Path(__file__).parents[1] / "evals" / "benchmark_v1" / "formal_natural_v2"


def _payload() -> dict:
    return json.loads((ROOT / "execution_states.json").read_text(encoding="utf-8"))


def test_all_natural_cases_have_fixture_bound_execution_state() -> None:
    source = json.loads((ROOT / "preview_source.json").read_text(encoding="utf-8"))
    states = _payload()["execution_states"]

    assert set(states) == {case["case_id"] for case in source["cases"]}
    assert len(states) == 36


def test_modify_cases_have_history_current_outfit_and_adjustment_ledger() -> None:
    states = _payload()["execution_states"]
    modify = [state for case_id, state in states.items() if case_id.startswith("NAT-M")]

    assert len(modify) == 6
    for state in modify:
        assert [turn["role"] for turn in state["prior_turns"]] == ["user", "assistant"]
        context = state["session_context"]
        assert context["current_outfit_id"]
        assert context["current_item_keys"]
        assert context["adjustment_ledger"][0]["version"] == 1
        assert context["active_task_state"]["task_type"] == "outfit_modify"


def test_resume_cases_have_recovery_checkpoint() -> None:
    source = json.loads((ROOT / "preview_source.json").read_text(encoding="utf-8"))
    states = _payload()["execution_states"]
    resume_ids = {
        case["case_id"]
        for case in source["cases"]
        if case["interaction_type"] == "business_resume"
    }

    assert len(resume_ids) == 7
    assert all(states[case_id]["session_context"]["recovery_checkpoint"] for case_id in resume_ids)


def test_item_and_compatibility_cases_have_required_selected_objects() -> None:
    states = _payload()["execution_states"]

    for case_id in (f"NAT-I{index:02d}" for index in range(1, 7)):
        assert states[case_id]["session_context"]["selected_item_keys"]
        assert states[case_id]["execution_input_patch"]["anchor_item_key"]
    assert states["NAT-I05"]["prior_turns"]
    for case_id in (f"NAT-C{index:02d}" for index in range(1, 7)):
        candidate = states[case_id]["session_context"]["candidate_item"]
        assert candidate["ownership"] == "external_candidate_not_wardrobe"
        assert states[case_id]["execution_input_patch"]["candidate_fact_reference"]


def test_api_runtime_materializes_fixture_keys_to_real_item_ids() -> None:
    executor = ApiPilotExecutor.__new__(ApiPilotExecutor)
    result = executor._materialize_result_json(
        {"recommendations": [{"item_keys": ["white_shirt", "black_loafers"]}]}
    )

    assert result == {
        "recommendations": [
            {
                "item_ids": [
                    fixture_item_id("white_shirt"),
                    fixture_item_id("black_loafers"),
                ]
            }
        ]
    }
