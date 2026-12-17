from copy import deepcopy

import pytest

from styleforge.agentic.context.assembler import ContextAssembler
from styleforge.agentic.harness import StyleForgeHarness
from tests.test_agentic_batch_recommendation import FakeLlm, _environment, _state, _reviews, _tool, _INSTRUCTIONS
from tests.test_stability_regressions import FIRST_SETS, repair_payload


@pytest.mark.parametrize("agent", ["critic", "critic_batch"])
def test_review_does_not_promote_system_clock_to_user_context(agent):
    original = {"current_date": "2026-10-31", "decision": "ready", "missing": []}
    state = {"request": "日常搭配", "grounding_context": deepcopy(original)}
    context = ContextAssembler().assemble(agent, state)
    assert context.grounding is None
    assert state["grounding_context"] == original
    assert ContextAssembler().assemble("stylist", state).grounding == original


@pytest.mark.parametrize("agent", ["critic", "critic_batch"])
def test_review_keeps_user_date_and_researched_evidence(agent):
    evidence = object()
    state = {"request": "下周去上海", "research_evidence": evidence,
             "grounding_context": {"current_date": "2026-10-31", "explicit_date": "2026-11-03",
                                   "date_expression": "下周", "destination_city": "上海"}}
    context = ContextAssembler().assemble(agent, state)
    assert context.research_evidence is evidence
    assert context.grounding == {"explicit_date": "2026-11-03", "date_expression": "下周", "destination_city": "上海"}


def test_later_revision_keeps_its_target_when_first_tool_fails():
    first = _reviews(True, False, False)
    directive = repair_payload()["repairs"][0]["revision_directive"]
    for row in first["reviews"][1:]:
        row["revision_directive"] = deepcopy(directive)
    repaired_ids = ["top-3", "bottom-3", "shoe-1"]
    llm = FakeLlm([
        ({"control": "CONTINUE", "decision_summary": "生成"}, [_tool(ids) for ids in FIRST_SETS[:3]]),
        first,
        ({"control": "CONTINUE", "decision_summary": "修订"},
         [_tool(["nonexistent-item"]), _tool(repaired_ids)]),
        _reviews(True, False, False, True),
    ])
    harness = StyleForgeHarness(llm=llm, environment=_environment(), instructions_root=_INSTRUCTIONS,
                                max_model_calls=4)
    result = harness.invoke_batch_recommend(_state(), target_candidates=3)
    second = result["batch_round_diagnostics"][1]
    assert second["agent_valid_candidate_count"] == 1
    assert not second["invalid_candidates"]
    assert second["tool_failure_count"] == 1
    assert repaired_ids in [entry["item_ids"] for entry in result["candidates"]]
    assert second["comparison"]["compared_count"] == 4
    assert harness.runtime.failed_tool_calls == 1
    assert llm.call_count == 4


@pytest.mark.parametrize("arguments", [
    _tool(["nonexistent-item"])["arguments"],
    {**_tool([])["arguments"]},
    {"plan": _tool(FIRST_SETS[0])["arguments"]["plan"]},
])
def test_rejected_modify_is_not_reported_as_success(arguments):
    harness = StyleForgeHarness(llm=FakeLlm([]), environment=_environment(), instructions_root=_INSTRUCTIONS)
    result = harness.runtime.execute_tool(
        "modify_outfit",
        arguments,
        state=_state(),
        agent="stylist",
    )
    assert result.status == "error"
    assert result.error_code == "TOOL_INPUT_INVALID"
    assert not result.state_updates
    assert harness.runtime.failed_tool_calls == 1
    assert harness.runtime.successful_tool_calls == 0
