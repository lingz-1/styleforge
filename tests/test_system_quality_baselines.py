from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from evals.quality_benchmark import load_quality_cases
from evals.system_quality_baselines import (
    CategoryBaseline,
    RetrievalSingleLlmBaseline,
    _normalize_single_llm_payload,
)
from evals.wardrobe_fixtures import fixture_item_id, load_fixture


SYSTEM_CASES_V3 = Path(__file__).resolve().parent.parent / "evals/cases/system_quality_v3.json"


class _Ranker:
    def score(self, query, items, *, occasion, slot):
        return (
            {item.item_id: float(len(items) - index) for index, item in enumerate(items)},
            {"mode": "fake_fashionclip", "slot": slot},
        )


class _SingleCallLlm:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.calls: list[dict] = []

    def chat_json(self, **kwargs):
        self.calls.append(kwargs)
        return self.payload, SimpleNamespace(
            to_dict=lambda: {
                "provider_attempts": 1,
                "retries": 0,
                "latency_ms": 25,
                "prompt_tokens": 100,
                "completion_tokens": 20,
            }
        )


def _case(case_id: str):
    return next(case for case in load_quality_cases(SYSTEM_CASES_V3) if case.case_id == case_id)


def test_b0_random_valid_is_deterministic_and_returns_three_outfits() -> None:
    case = _case("V3-R01")
    fixture = load_fixture(case.fixture)
    baseline = CategoryBaseline("B0", seed=7)

    first = baseline.execute(case, fixture).payload
    second = baseline.execute(case, fixture).payload

    assert first["status"] == "completed"
    assert first["task_type"] == "outfit_recommend"
    assert len(first["result"]["recommendations"]) == 3
    assert first["result"]["recommendations"] == second["result"]["recommendations"]
    allowed = set(fixture.item_ids)
    assert all(set(outfit["item_ids"]) <= allowed for outfit in first["result"]["recommendations"])


def test_b1_item_advice_keeps_anchor_in_every_outfit() -> None:
    case = _case("V3-I01")
    fixture = load_fixture(case.fixture)
    payload = CategoryBaseline("B1", ranker=_Ranker()).execute(case, fixture).payload

    anchor_id = fixture_item_id(case.anchor_item_key)
    assert payload["status"] == "completed"
    assert len(payload["result"]["sample_outfits"]) == 3
    assert all(anchor_id in outfit["item_ids"] for outfit in payload["result"]["sample_outfits"])


def test_b0_modify_changes_only_target_slot() -> None:
    case = _case("V3-M01")
    fixture = load_fixture(case.fixture)
    payload = CategoryBaseline("B0", seed=11).execute(case, fixture).payload

    result = payload["result"]
    assert payload["status"] == "completed"
    assert len(result["alternatives"]) == 1
    assert result["replaced_item_ids"] == [fixture_item_id("polyvore_raw_196144884")]
    assert fixture_item_id("polyvore_raw_151616863") in result["locked_item_ids"]
    assert fixture_item_id("polyvore_raw_95456824") in result["locked_item_ids"]


def test_b0_reports_infeasible_when_core_slots_are_absent() -> None:
    case = _case("V3-R12")
    payload = CategoryBaseline("B0").execute(case, load_fixture(case.fixture)).payload

    assert payload["status"] == "infeasible"
    assert payload["result"]["recommendations"] == []


def test_b2_uses_exactly_one_generation_llm_call() -> None:
    case = _case("V3-S01")
    llm = _SingleCallLlm(
        {
            "task_type": "style_advice",
            "status": "completed",
            "result": {"title": "极简通勤", "summary": "控制颜色和轮廓"},
        }
    )
    payload = (
        RetrievalSingleLlmBaseline(ranker=_Ranker(), llm=llm)
        .execute(case, load_fixture(case.fixture))
        .payload
    )

    assert len(llm.calls) == 1
    assert payload["llm_call_count"] == 1
    assert payload["_total_llm_call_count"] == 1
    assert payload["llm_usage"]["foreground"]["total_tokens"] == 120
    assert payload["task_type"] == "style_advice"


def test_b2_always_exposes_anchor_and_current_outfit_to_the_single_call() -> None:
    case = _case("V3-M01")
    llm = _SingleCallLlm(
        {
            "task_type": "outfit_modify",
            "status": "completed",
            "result": {"alternatives": []},
        }
    )

    payload = (
        RetrievalSingleLlmBaseline(ranker=_Ranker(), llm=llm)
        .execute(case, load_fixture(case.fixture))
        .payload
    )
    context = json.loads(llm.calls[0]["user"])
    candidate_ids = {item["item_id"] for item in context["candidate_items"]}
    current_ids = {fixture_item_id(key) for key in case.current_item_keys}

    assert current_ids <= candidate_ids
    assert set(payload["_baseline_diagnostics"]["forced_context_item_ids"]) == current_ids


def test_b2_exposes_anchor_fact_and_item_advice_taxonomy() -> None:
    case = _case("V3-I01")
    llm = _SingleCallLlm(
        {
            "task_type": "item_advice",
            "status": "completed",
            "result": {"sample_outfits": []},
        }
    )

    RetrievalSingleLlmBaseline(ranker=_Ranker(), llm=llm).execute(
        case, load_fixture(case.fixture)
    )
    context = json.loads(llm.calls[0]["user"])

    assert context["anchor_item"]["item_id"] == fixture_item_id(case.anchor_item_key)
    assert "anchor_item means item_advice" in llm.calls[0]["system"]
    assert "wardrobe-grounded examples" in llm.calls[0]["system"]
    assert "wardrobe_matches" in context["required_result_shapes"]["style_advice"]
    assert "complete_outfit_count" in context["required_result_shapes"][
        "wardrobe_compatibility"
    ]
    assert "slot_counts" in context["required_result_shapes"]["wardrobe_gap"]


def test_b2_normalizes_compatibility_and_gap_result_contracts() -> None:
    task_type, _status, compatibility = _normalize_single_llm_payload(
        {
            "task_type": "wardrobe_compatibility",
            "status": "completed",
            "result": {
                "candidate_item": {"item_id": "candidate"},
                "sample_outfits": [
                    {"item_ids": ["candidate", "owned-1", "owned-2"]}
                ],
            },
        }
    )
    _gap_task, _gap_status, gap = _normalize_single_llm_payload(
        {
            "task_type": "wardrobe_gap",
            "status": "completed",
            "result": {"gaps": [{"slot": "shoes"}, {"slot": "dress"}]},
        }
    )

    assert task_type == "wardrobe_compatibility"
    assert compatibility["sample_outfits"][0]["wardrobe_item_ids"] == [
        "owned-1",
        "owned-2",
    ]
    assert "item_ids" not in compatibility["sample_outfits"][0]
    assert gap["gap_count"] == 2
    assert [entry["slot"] for entry in gap["gaps"]] == ["footwear", "one_piece"]
