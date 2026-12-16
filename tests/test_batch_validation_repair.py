from copy import deepcopy

import pytest

from styleforge.agentic.harness import StyleForgeHarness
from styleforge.llm.client import LlmUnavailable
from tests.test_agentic_batch_recommendation import (
    FakeLlm, _environment, _state, _reviews, _tool, _INSTRUCTIONS,
)
from tests.test_stability_regressions import FIRST_SETS, repair_payload


def turn(item_sets):
    return ({"control": "CONTINUE", "decision_summary": "生成候选"}, [_tool(ids) for ids in item_sets])


@pytest.mark.parametrize("invalid_ids", [
    ["top-3", "bottom-3"],
    ["top-3", "shoe-3"],
    FIRST_SETS[0],
])
def test_invalid_candidate_repaired_by_generator_before_single_review(invalid_ids):
    llm = FakeLlm([turn([*FIRST_SETS[:2], invalid_ids]), turn([FIRST_SETS[2]]), _reviews(True, True, True)])
    harness = StyleForgeHarness(llm=llm, environment=_environment(), instructions_root=_INSTRUCTIONS,
                                max_model_calls=3)
    result = harness.invoke_batch_recommend(_state(), target_candidates=3)
    row = result["batch_round_diagnostics"][0]
    assert row["agent_valid_candidate_count"] == 2
    assert row["validation_repair"]["repaired_count"] == 1
    assert row["grounded_fill_count"] == 0
    assert llm.call_count == 3
    assert "【候选校验修复】" in llm.calls[1]["user"]
    assert "issues" in llm.calls[1]["user"]
    assert "本轮只修复指定的 1 套候选" in llm.calls[1]["user"]
    assert "【候选校验修复】" not in llm.calls[2]["user"]
    assert {tuple(e["item_ids"]) for e in result["candidates"]} == {tuple(ids) for ids in FIRST_SETS[:3]}
    assert {e["_critic_review_cohort"] for e in result["candidates"]} == {1}


@pytest.mark.parametrize("slot,missing_ids", [
    ("footwear", ["top-3", "bottom-3"]),
    ("bottom", ["top-3", "shoe-3"]),
])
def test_validation_feedback_binds_missing_slot_to_visible_items(slot, missing_ids):
    llm = FakeLlm([turn([*FIRST_SETS[:2], missing_ids]), turn([FIRST_SETS[2]]), _reviews(True, True, True)])
    harness = StyleForgeHarness(llm=llm, environment=_environment(), instructions_root=_INSTRUCTIONS,
                                max_model_calls=3)
    result = harness.invoke_batch_recommend({**_state(), "semantic_required_slots": [slot]}, target_candidates=3)
    feedback = result["batch_round_diagnostics"][0]["invalid_candidates"][0]
    assert feedback["missing_required_slots"] == [slot]
    assert slot not in feedback["item_ids_by_slot"]
    options = feedback["visible_options_by_missing_slot"][slot]
    assert options
    assert not set(options).intersection(missing_ids)
    assert "visible_options_by_missing_slot" in llm.calls[1]["user"]


@pytest.mark.parametrize("repair", [turn([["top-3", "bottom-3"]]), turn([FIRST_SETS[0]]),
                                    LlmUnavailable("unavailable"), {"bad_protocol": True}])
def test_unsuccessful_repair_is_bounded_and_preserves_valid_candidates(repair):
    llm = FakeLlm([turn([*FIRST_SETS[:2], ["top-3", "bottom-3"]]), repair, _reviews(True, True, True)])
    harness = StyleForgeHarness(llm=llm, environment=_environment(), instructions_root=_INSTRUCTIONS,
                                max_model_calls=3)
    result = harness.invoke_batch_recommend(_state(), target_candidates=3)
    row = result["batch_round_diagnostics"][0]
    assert row["validation_repair"]["repaired_count"] == 0
    assert row["grounded_fill_count"] == 1
    assert llm.call_count == 3
    assert all(ids in [e["item_ids"] for e in result["candidates"]] for ids in FIRST_SETS[:2])
    assert len({tuple(sorted(e["item_ids"])) for e in result["candidates"]}) == 3


def test_repair_does_not_spend_last_call_needed_for_review():
    llm = FakeLlm([turn([*FIRST_SETS[:2], ["top-3", "bottom-3"]]), _reviews(True, True, True)])
    harness = StyleForgeHarness(llm=llm, environment=_environment(), instructions_root=_INSTRUCTIONS,
                                max_model_calls=2)
    result = harness.invoke_batch_recommend(_state(), target_candidates=3)
    row = result["batch_round_diagnostics"][0]
    assert row["validation_repair"]["status"] == "transaction_budget_skipped"
    assert row["grounded_fill_count"] == 1
    assert llm.call_count == 2
    assert all(e["_review_source"] == "critic" for e in result["candidates"])


@pytest.mark.parametrize("budget", [3, 4])
def test_directive_repair_requires_whole_revision_transaction(budget):
    # A vetoed approval requires directive repair. Low scores alone are advisory.
    reviews = _reviews(True, True, True, item_sets=FIRST_SETS[:3])
    reviews["reviews"][2]["intent_checks"][0].update(status="contradicted", evidence="鞋履与场合要求冲突")
    script = [turn(FIRST_SETS[:3]), reviews]
    if budget == 4:
        script.extend([
            turn([["top-3", "bottom-3", "shoe-1"]]),
            _reviews(True, True, False, True),
        ])
    llm = FakeLlm(script)
    harness = StyleForgeHarness(llm=llm, environment=_environment(), instructions_root=_INSTRUCTIONS,
                                max_model_calls=budget)
    result = harness.invoke_batch_recommend(_state(), target_candidates=3)
    row = result["batch_round_diagnostics"][0]
    assert row["directive_repair"]["status"] == "transaction_budget_skipped"
    assert row["revision_scheduled_count"] == (0 if budget == 3 else 1)
    assert llm.call_count == (2 if budget == 3 else 4)


def test_existing_actionable_candidate_avoids_unnecessary_directive_call():
    reviews = _reviews(True, True, False, True, True, True, item_sets=FIRST_SETS)
    reviews["reviews"][2]["revision_directive"] = deepcopy(repair_payload()["repairs"][0]["revision_directive"])
    for row in reviews["reviews"][3:]:
        row["intent_checks"][0].update(status="contradicted", evidence="鞋履与场合要求冲突")
    replacement = ["top-3", "bottom-3", "shoe-1"]
    llm = FakeLlm([turn(FIRST_SETS), reviews, turn([replacement]), _reviews(*([True] * 7))])
    harness = StyleForgeHarness(llm=llm, environment=_environment(), instructions_root=_INSTRUCTIONS,
                                max_model_calls=4)
    harness.batch_recommendation._has_visual_facts = lambda: True
    result = harness.invoke_batch_recommend(_state(), target_candidates=3)
    row = result["batch_round_diagnostics"][0]
    assert row["directive_repair"]["status"] == "not_needed"
    assert row["revision_scheduled_count"] == 1
    assert llm.call_count == 4
