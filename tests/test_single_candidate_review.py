from copy import deepcopy

import pytest

from styleforge.agentic.agents.critic.graph import make_critic_node
from styleforge.agentic.candidate_revision import CandidateVersion
from styleforge.agentic.environment import Draft, Environment
from styleforge.agentic.harness import StyleForgeHarness
from styleforge.agentic.graph.main import _critic_has_hard_constraint_violation
from styleforge.agentic.task_spec import TaskSpec
from styleforge.llm.client import LlmUnavailable
from styleforge.models.agentic_contract import EnvironmentFacts
from tests.helpers import make_item
from tests.llm.fake_llm import FakeLlm


def _reviews(*scores, statuses=None):
    return {"reviews": [{
        "candidate_index": index, "approved": score >= 7, "issues": [],
        "feedback": "改善鞋履配色" if score < 7 else "", "evidence_summary": "依据本套真实配色",
        "fact_check": {"item_indices": [1, 2], "missing_required_slots": []},
        "intent_checks": [[0, statuses[index - 1] if statuses else "supported", [1, 2], "本套事实依据"]],
        "dimension_scores": [score] * 5,
    } for index, score in enumerate(scores, 1)], "preference_order": list(range(1, len(scores) + 1))}


def _setup(script, **kwargs):
    environment = Environment(None, [make_item("dress", "dress", "Blue dress", "blue"),
                                     *[make_item(f"shoe-{i}", "shoes", f"Flat shoes {i}", "black")
                                       for i in range(3)]], EnvironmentFacts())
    llm = FakeLlm(script)
    harness = StyleForgeHarness(llm=llm, environment=environment, target_candidates=1, **kwargs)
    def draft(i):
        return Draft(environment.snapshot_outfit(f"outfit-{i}", ["dress", f"shoe-{i}"]))
    spec = TaskSpec(request="保留裙子，只换鞋子", task_type="outfit_modify", goal="仅更换鞋子", preserve_slots=("one_piece",))
    state = {**spec.state_fields(),
             "base_draft": draft(0), "working_draft": draft(1), "semantic_preserve_slots": ["one_piece"],
             "auto_submit_after_modify": True, "run_id": "review-test"}
    return harness, llm, state, draft


@pytest.mark.parametrize("score,status,approved", [(8, "supported", True), (6, "supported", False),
                                                   (9, "unknown", False), (9, "contradicted", False)])
def test_single_critic_uses_shared_evidence_protocol(score, status, approved):
    harness, llm, state, _ = _setup([_reviews(score, statuses=[status])])
    out = make_critic_node(harness.runtime)(state)
    assert out["critic_result"].approved is approved
    assert out["critic_result"].dimension_scores.request_relevance == score
    assert out["critic_assessment"]["constraint_status"] == {
        "supported": "satisfied", "unknown": "unknown", "contradicted": "violated"}[status]
    assert "reviews" in llm.calls[0]["json_schema"]["properties"]
    assert "修改前原始搭配事实" in llm.calls[0]["user"]
    assert "明确要求原样保留的 ID：dress" in llm.calls[0]["user"]
    assert harness.llm_usage["by_agent"] == {"critic": 1}


@pytest.mark.parametrize("score,status,selected", [(9, "supported", 2), (6, "supported", 1),
                                                  (4, "supported", 1), (9, "unknown", 1),
                                                  (9, "contradicted", 1)])
def test_single_revision_compares_old_and_new_in_one_call(score, status, selected):
    harness, llm, state, draft = _setup([_reviews(6), _reviews(6, score, statuses=["supported", status])])
    node = make_critic_node(harness.runtime)
    first = node(state)
    baseline = deepcopy(first["reviewed_candidate"])
    state.update({**first, "revision_baseline": baseline, "working_draft": draft(2)})
    out = node(state)
    assert out["working_draft"].outfit.item_ids == ["dress", f"shoe-{selected}"]
    assert out["reviewed_candidate"]["version"] == selected
    assert state["revision_baseline"] == baseline
    assert out["revision_terminal"] and harness.model_calls == 2
    assert "候选1：dress,shoe-1" in llm.calls[1]["user"]
    assert "候选2：dress,shoe-2" in llm.calls[1]["user"]


@pytest.mark.parametrize("error", [LlmUnavailable("private timeout"), {"bad": True}])
def test_comparison_failure_preserves_original_review_and_layers(error):
    harness, _, state, draft = _setup([_reviews(6), error], max_model_calls=2)
    node = make_critic_node(harness.runtime)
    first = node(state)
    state.update({**first, "revision_baseline": first["reviewed_candidate"], "working_draft": draft(2)})
    out = node(state)
    assert out["critic_result"] == first["critic_result"]
    assert out["working_draft"].outfit.item_ids == ["dress", "shoe-1"]
    assert out["candidate_revision"]["reason"] == "comparison_unavailable"
    assert "private timeout" not in str(out)


def test_unchanged_revision_does_not_spend_another_review_call():
    harness, _, state, _ = _setup([_reviews(6)])
    node = make_critic_node(harness.runtime)
    first = node(state)
    state.update(**first, revision_baseline=first["reviewed_candidate"])
    out = node(state)
    assert out["candidate_revision"]["reason"] == "unchanged_revision"
    assert harness.model_calls == 1


def test_checkpoint_restoration_does_not_share_nested_mutable_state():
    harness, _, state, _ = _setup([_reviews(6)])
    first = make_critic_node(harness.runtime)(state)
    checkpoint = CandidateVersion.model_validate(first["reviewed_candidate"])
    restored = checkpoint.updates()
    restored["working_draft"].outfit.item_ids.append("injected")
    restored["critic_result"].issues.append("mutated")
    assert "injected" not in checkpoint.outfit.item_ids and "mutated" not in checkpoint.review.issues


def _replace(old, new):
    return ({"control": "CONTINUE", "decision_summary": "局部替换"}, [{"name": "modify_outfit", "arguments": {
        "plan": {"ops": [{"action": "replace", "item_id": old, "replacement_item_id": new}]},
    }}])


@pytest.mark.parametrize("score", [4, 6, 8])
def test_full_modify_graph_stages_the_comparison_winner(score):
    harness, _, state, _ = _setup([_replace("shoe-0", "shoe-1"), _reviews(6),
                                  _replace("shoe-1", "shoe-2"), _reviews(6, score)])
    out = harness.invoke_direct_styling({**state, "working_draft": state["base_draft"]})
    selected = 2 if score > 6 else 1
    assert out["status"] == "done"
    assert out["candidates"][0]["item_ids"] == ["dress", f"shoe-{selected}"]
    assert out["candidates"][0]["candidate_version"] == selected
    assert harness.model_calls == 4
    assert out["base_draft"].outfit.item_ids == ["dress", "shoe-0"]
    assert not out.get("candidate_recovered")


def test_revision_model_timeout_returns_first_candidate_instead_of_failing_task():
    harness, _, state, _ = _setup([_replace("shoe-0", "shoe-1"), _reviews(6),
                                  LlmUnavailable("timeout")])
    out = harness.invoke_direct_styling({**state, "working_draft": state["base_draft"]})
    assert out["status"] == "done" and out["candidates"][0]["item_ids"] == ["dress", "shoe-1"]
    assert out["candidates"][0]["revision"]["reason"] == "revision_generation_unavailable"
    assert not out["candidates"][0]["review"]["approved"]
    assert harness.model_calls == 3


def test_invalid_revision_restores_reviewed_candidate_without_heuristic_recovery():
    harness, _, state, _ = _setup([_replace("shoe-0", "shoe-1"), _reviews(6), _replace("shoe-1", "shoe-0")])
    out = harness.invoke_direct_styling({**state, "working_draft": state["base_draft"]})
    assert out["status"] == "done" and out["candidates"][0]["item_ids"] == ["dress", "shoe-1"]
    assert out["candidates"][0]["revision"]["reason"] == "revision_invalid"
    assert harness.model_calls == 3 and not out.get("candidate_recovered")


def test_unknown_evidence_stops_quality_revision_in_single_graph():
    harness, _, state, _ = _setup([_replace("shoe-0", "shoe-1"), _reviews(9, statuses=["unknown"])])
    out = harness.invoke_direct_styling({**state, "working_draft": state["base_draft"]})
    assert harness.model_calls == 2
    assert out["candidates"][0]["_review_assessment"]["next_action"] == "gather_evidence"
    assert out["candidates"][0]["status"] == "DEGRADED_ACCEPTED"


def test_hard_constraint_violation_is_recovered_before_delivery():
    harness, _, state, _ = _setup([
        _replace("shoe-0", "shoe-1"),
        _reviews(9, statuses=["contradicted"]),
        _reviews(9, 8, statuses=["contradicted", "supported"]),
    ])

    out = harness.invoke_direct_styling(
        {**state, "working_draft": state["base_draft"]}
    )

    assert out["status"] == "done"
    assert out["candidate_recovery_attempted"] is True
    assert out["candidates"][0]["_review_assessment"]["constraint_status"] == "satisfied"


def test_recovered_candidate_with_hard_violation_ends_without_staging():
    harness, _, state, _ = _setup([
        _replace("shoe-0", "shoe-1"),
        _reviews(9, statuses=["contradicted"]),
        _reviews(9, 8, statuses=["contradicted", "contradicted"]),
    ])

    out = harness.invoke_direct_styling(
        {**state, "working_draft": state["base_draft"]}
    )

    assert out["status"] == "ended"
    assert out.get("candidates") in (None, [])
    assert out["candidate_recovery_attempted"] is True


def test_subjective_fit_goal_violation_is_quality_not_hard_constraint():
    assert _critic_has_hard_constraint_violation({
        "critic_assessment": {"constraint_status": "violated"},
        "semantic_fit_goals": [{
            "priority": "required",
            "evidence_basis": "visible_assessment",
            "goal": "整体更正式一点",
        }],
    }) is False
    assert _critic_has_hard_constraint_violation({
        "critic_assessment": {"constraint_status": "violated"},
        "semantic_fit_goals": [{
            "priority": "required",
            "evidence_basis": "product_verification",
            "goal": "鞋履需要防水",
        }],
    }) is True


def test_supported_product_goal_is_not_hard_failed_by_subjective_fit_miss():
    assert _critic_has_hard_constraint_violation({
        "critic_assessment": {"constraint_status": "violated"},
        "semantic_fit_goals": [
            {
                "priority": "required",
                "evidence_basis": "product_verification",
                "goal": "鞋履适合久站",
            },
            {
                "priority": "required",
                "evidence_basis": "visible_assessment",
                "goal": "整套不要太薄",
            },
        ],
        "critic_diagnostics": [{
            "reviews": [{
                "fact_check": {
                    "objective_evidence": {
                        "rows": [{"status": "supported"}],
                    },
                },
            }],
        }],
    }) is False
