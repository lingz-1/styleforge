from copy import deepcopy

import pytest

from styleforge.models.task import TaskExecutionInput
from styleforge.models.agentic_contract import ReviewDimensionScores, ReviewResult
from styleforge.agentic.review_policy import review_assessment, revision_survivors
from styleforge.workflow.task_workflow import MultiTaskWorkflow
from tests.test_semantic_slot_requirements import _environment


def test_unchecked_constraints_cannot_request_acceptance():
    decision = review_assessment(ReviewResult(approved=True), constraints_checked=False)
    assert decision.constraint_status == "unknown"
    assert decision.next_action == "gather_evidence"


def test_revisions_preserve_scenarios_and_invalid_reviews_keep_baselines():
    reviews = [ReviewResult(approved=True, dimension_scores={
        field: score for field in ReviewDimensionScores.model_fields
    }) for score in (8, 5, 9, 6)]
    assessments = [review_assessment(r).model_dump() for r in reviews]
    assert revision_survivors(reviews, 2, assessments=assessments) == [2, 0]
    scenes = ["office", "party", "office", "party"]
    assert revision_survivors(reviews, 2, assessments=assessments, scenarios=scenes) == [2, 3]
    assessments[3]["constraint_status"] = "violated"
    assert revision_survivors(reviews, 2, assessments=assessments, scenarios=scenes) == [2, 1]
    assessments[2]["protocol_status"] = "invalid"
    assert revision_survivors(reviews, 2, assessments=assessments, scenarios=scenes) == [0, 1]


def setup_delivery():
    env = _environment()
    ids = ["top-1", "bottom-1", "shoe-1"]
    snapshot = env.snapshot_outfit("saved", ids)
    snapshot.reasoning = "衬衫搭长裤。"
    candidate = dict(item_ids=ids, outfit=snapshot.model_dump(mode="json"),
                     environment_valid=True, status="STAGED")
    return (object.__new__(MultiTaskWorkflow),
            TaskExecutionInput(user_id="u", request="周末穿什么", max_results=1),
            dict(status="done", candidates=[candidate]),
            {i.item_id: i.item_type for i in env.wardrobe_items})


def test_restore_snapshot_is_repeatable_and_does_not_mutate_input():
    workflow, task, outcome, types = setup_delivery()
    original = deepcopy(outcome)
    for _ in range(2):
        result = workflow._agentic_recommend_to_result(task, outcome, types)
        assert "衬衫搭长裤。" in result["structured_result"]["recommendations"][0]["reasons"]
        assert original == outcome


@pytest.mark.parametrize("problem", ["unknown", "duplicate", "snapshot", "slot", "contradiction",
                                     "blocked", "status_missing", "not_verified"])
def test_untrusted_candidates_are_not_promoted_by_fallback(problem):
    workflow, task, outcome, types = setup_delivery()
    row = outcome["candidates"][0]
    if problem in ("unknown", "duplicate"):
        row.pop("outfit")
        row["item_ids"].append("missing" if problem == "unknown" else "top-1")
    elif problem == "snapshot":
        row["outfit"]["items"][0]["item_id"] = "top-2"
    elif problem == "slot":
        row["outfit"]["items"][0]["item_type"] = "shoes"
    elif problem == "contradiction":
        row["_review_assessment"] = {"constraint_status": "violated"}
    elif problem == "blocked":
        row["status"] = "REJECTED"
    elif problem == "status_missing":
        row.pop("status")
    else:
        row["environment_valid"] = "false"
    outcome["unresolved_product_requirement_sources"] = ["鞋底防滑"]
    result = workflow._agentic_recommend_to_result(task, outcome, types)
    assert not result["structured_result"]["recommendations"]
    choice, _ = workflow._harness_modify_alternative(
        task, {"item_ids": ["top-2", "bottom-1", "shoe-1"]}, outcome, types)
    assert choice is None
