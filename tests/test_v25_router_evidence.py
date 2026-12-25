"""Do not execute or silently weaken unbound functional product requirements."""

import pytest

from styleforge.orchestration.semantic_constraints import product_verification_issues
from styleforge.orchestration.semantic_router import LlmTaskRouter
from tests.helpers import make_item
from tests.llm.fake_llm import FakeLlm


def _payload(slot="outfit", **changes):
    return {
        "task_type": "outfit_recommend",
        "fit_goals": [{
            "slot": slot, "source_text": "跳跃训练", "goal": "训练支撑",
            "priority": "required", "evidence_basis": "product_verification",
            "capability": "training", "verification_terms": ["training", "support"],
            **changes,
        }],
    }


def test_unresolved_product_slot_degrades_to_clarification_with_evidence_intact():
    llm = FakeLlm([_payload(), _payload()])
    outcome = LlmTaskRouter(llm).route("跳跃训练穿什么")
    extracted = outcome.route.extracted
    assert extracted["needs_clarification"] and extracted["clarification_question"]
    assert outcome.llm_usage["logical_calls"] == llm.call_count == 2
    assert "concrete_evidence_slot_required" in llm.calls[1]["user"]
    assert all(row["status"] == "invalid_output" for row in outcome.llm_usage["call_timings"])
    goals = extracted["task_spec"]["fit_goals"]
    assert goals[0]["priority"] == "required"
    assert goals[0]["evidence_basis"] == "product_verification"
    assert goals[0]["verification_terms"] == ["training", "support"]
    assert product_verification_issues([make_item("t", "top", "Training support")], goals)


@pytest.mark.parametrize("retry", [
    {"task_type": "outfit_recommend", "fit_goals": []},
    _payload("footwear", priority="preferred"),
    _payload("footwear", evidence_basis="visible_assessment"),
    _payload("footwear", capability="warmth"),
])
def test_retry_cannot_erase_user_required_function(retry):
    outcome = LlmTaskRouter(FakeLlm([_payload(), retry])).route("跳跃训练穿什么")
    assert outcome.route.extracted["needs_clarification"]
    assert outcome.route.extracted["fit_goals"][0]["evidence_basis"] == "product_verification"
    assert outcome.route.extracted["fit_goals"][0]["priority"] == "required"


def test_valid_repair_still_requires_catalog_evidence_from_the_bound_item():
    outcome = LlmTaskRouter(FakeLlm([_payload(), _payload("footwear")])).route("跳跃训练穿什么")
    extracted = outcome.route.extracted
    assert not extracted.get("needs_clarification")
    assert "footwear" in extracted["required_slots"]
    assert extracted["fit_goals"][0]["slot"] == "footwear"
    items = [make_item("t", "top", "Training support"), make_item("s", "shoes", "Loafers")]
    assert product_verification_issues(items, extracted["fit_goals"])


def test_unknown_source_cannot_become_a_product_clarification():
    llm = FakeLlm([_payload(), _payload()])
    with pytest.raises(ValueError, match="not grounded"):
        LlmTaskRouter(llm).route("只是日常穿搭")


def test_no_extra_provider_attempt_when_budget_is_one():
    outcome = LlmTaskRouter(FakeLlm([_payload()])).route("跳跃训练穿什么", max_calls=1)
    assert outcome.route.extracted["needs_clarification"]
    assert outcome.llm_usage["logical_calls"] == 1


def test_verified_activity_cites_use_description_without_expanding_eligibility():
    from styleforge.services.requirement_evidence import build_candidate_evidence_matrix

    goal = _payload("footwear")["fit_goals"][0]
    def evidence(description, features):
        shoe = make_item("shoe", "shoes", "低帮鞋", features=features, description=description)
        return build_candidate_evidence_matrix(
            candidate_index=1, items=[shoe], fit_goals=[goal], requirements=[goal["source_text"]]
        ).rows[0]

    row = evidence("适用于训练和健身", ["sport"])
    assert row.evidence[0].quote == "适用于训练和健身"
    assert row.evidence[1].quote == "sport"
    assert evidence("适用于训练和健身", []).status == "unknown"
    assert all(c.source != "catalog_description" for c in evidence("不适合训练", ["sport"]).evidence)
