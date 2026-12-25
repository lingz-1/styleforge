"""Stage 4 primary chain: OUTFIT_MODIFY runs the Agent loop as the real chain.

The Harness is the only modify chain:
the loop outcome is wrapped into the OutfitModifyResult contract, committed to
task_runs, and — when it produces a completed outfit — persisted to
candidate_outfits so a later turn can re-anchor on it by outfit_id
(multi-turn grounding).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from copy import deepcopy

import pytest

from styleforge.models.task import TaskExecutionInput
from styleforge.orchestration.task_router import TaskType
from styleforge.repositories.catalog_repository import upsert_items
from styleforge.repositories.database import database_session, initialize_database
from styleforge.repositories.wardrobe_repository import add_items
from styleforge.workflow.task_workflow import MultiTaskWorkflow, _base_fit_goal_support

from tests.helpers import ExplicitSemanticRouter, make_item
from tests.llm.shared_review_llm import SharedReviewLlm as FakeLlm


def _seed(database_path: str) -> None:
    items = [
        make_item("top-1", "top", "白衬衫", "white"),
        make_item("bottom-1", "pants", "黑色西裤", "black"),
        make_item("coat-1", "outwear", "灰色大衣", "gray"),
        make_item("shoes-1", "shoes", "黑色皮鞋", "black"),
        make_item("sneakers-1", "shoes", "白色运动鞋", "white"),
    ]
    with database_session(database_path) as connection:
        upsert_items(connection, items, "test")
        add_items(connection, "u", [item.item_id for item in items])


def _workflow(database_path: str, llm: Any) -> MultiTaskWorkflow:
    return MultiTaskWorkflow(
        database_path=database_path,
        knowledge_root=Path("knowledge"),
        llm_client=llm,
        semantic_router=ExplicitSemanticRouter(TaskType.OUTFIT_MODIFY),
    )


@pytest.mark.parametrize("failure", ["budget_exhausted", "review_unavailable", "no_valid_candidates",
                                     "quality_rejected", "tool_failure", "missing_batch_result"])
def test_batch_failure_does_not_claim_insufficient_inventory(failure):
    result = object.__new__(MultiTaskWorkflow)._agentic_recommend_to_result(
        TaskExecutionInput(user_id="u", request="明天穿什么"),
        {"status": "batch_failed", "batch_failure_reason": failure}, {},
    )
    assert result["status"] == "failed" and result["retryable"]
    assert result["structured_result"]["delivery_status"] == "unknown"
    assert result["error_code"].startswith("BATCH_")


def test_protocol_failure_has_no_inventory_claim():
    result = object.__new__(MultiTaskWorkflow)._agentic_recommend_to_result(
        TaskExecutionInput(user_id="u", request="明天穿什么"),
        {"status": "agent_protocol_error"}, {},
    )
    assert result["status"] == "failed"
    assert result["retryable"]
    assert result["structured_result"]["satisfaction_status"] == "unknown"


def _modify_task() -> TaskExecutionInput:
    return TaskExecutionInput(
        user_id="u",
        request="这双鞋不喜欢，帮我换双舒适的运动鞋",
        current_outfit_id="outfit-1",
        current_item_ids=["top-1", "bottom-1", "coat-1", "shoes-1"],
    )


# ── execute() primary end-to-end against a real database ─────────────

# The one tool call the scripted Stylist makes: replace the leather shoes with
# the sneakers, keeping the rest of the outfit (Harness modify contract).
_REPLACE_SHOES = {
    "name": "modify_outfit",
    "arguments": {
        "intent": {
            "message": "这双鞋不喜欢，帮我换双舒适的运动鞋",
            "goal": "把当前皮鞋换成更舒适的运动鞋",
            "requirements": ["保留其他单品", "替换鞋履", "新鞋应舒适且为运动鞋"],
        },
        "plan": {
            "ops": [
                {
                    "action": "replace",
                    "item_id": "shoes-1",
                    "replacement_item_id": "sneakers-1",
                    "placement": {"region": "feet", "layer": "base"},
                }
            ],
            "reasoning": "换运动鞋更舒适",
        }
    },
}


@pytest.mark.parametrize("revision_score", [4, 8])
def test_revision_winner_is_the_only_persisted_modify_candidate(db_dsn: str, revision_score: int) -> None:
    initialize_database(db_dsn)
    _seed(db_dsn)
    with database_session(db_dsn) as connection:
        upsert_items(connection, [make_item("sneakers-2", "shoes", "灰色运动鞋", "gray")], "test")
        add_items(connection, "u", ["sneakers-2"])
    revision = deepcopy(_REPLACE_SHOES)
    revision["arguments"]["plan"]["ops"][0].update(
        item_id="sneakers-1", replacement_item_id="sneakers-2")
    def review(score: int) -> dict:
        return {"approved": score >= 7, "issues": [], "feedback": "优化配色" if score < 7 else "",
                "dimension_scores": dict.fromkeys(("request_relevance", "request_specificity",
                                                   "outfit_coordination", "wearability", "freshness"), score)}
    llm = FakeLlm([
        ({"decision_summary": "替换鞋子", "control": "CONTINUE"}, [_REPLACE_SHOES]), review(6),
        ({"decision_summary": "局部修订", "control": "CONTINUE"}, [revision]), review(revision_score),
        {"evidence": []},
    ])
    payload = _workflow(db_dsn, llm).execute(_modify_task())
    selected = "sneakers-2" if revision_score > 6 else "sneakers-1"
    rejected = "sneakers-1" if revision_score > 6 else "sneakers-2"
    alternative = payload["result"]["alternatives"][0]
    assert selected in alternative["item_ids"] and rejected not in alternative["item_ids"]
    assert alternative["replaced_item_ids"] == ["shoes-1"]
    assert alternative["dimension_scores"]["request_relevance"] == max(6, revision_score)
    assert payload["llm_call_count"] == 5
    with database_session(db_dsn) as connection:
        rows = connection.execute("SELECT item_ids_json FROM candidate_outfits").fetchall()
    assert len(rows) == 1 and selected in rows[0]["item_ids_json"] and rejected not in rows[0]["item_ids_json"]


@pytest.mark.parametrize("visible_goal", [False, True])
def test_execute_agentic_primary_end_to_end(db_dsn: str, visible_goal: bool) -> None:
    initialize_database(db_dsn)
    _seed(db_dsn)
    llm = FakeLlm(
        [
            # Stylist understands the request and acts in the same model turn.
            ({"decision_summary": "替换皮鞋", "control": "CONTINUE"}, [_REPLACE_SHOES]),
            # Main-Graph critic (chat_json)
            {"approved": True, "issues": [], "feedback": "已换成白色运动鞋",
             "dimension_scores": dict.fromkeys(("request_relevance", "request_specificity",
                                                "outfit_coordination", "wearability", "freshness"), 8)},
            # memory extraction (chat_json, outside the harness proxy)
            {"evidence": []},
        ]
    )
    workflow = _workflow(db_dsn, llm)

    if visible_goal:
        class ScopedRouter(ExplicitSemanticRouter):
            def route(self, *args, **kwargs):
                outcome = super().route(*args, **kwargs)
                outcome.route.extracted["fit_goals"] = [{
                    "slot": "footwear", "source_text": "运动鞋", "goal": "鞋型为运动鞋",
                    "priority": "required", "evidence_basis": "visible_assessment",
                }]
                return outcome
        workflow.semantic_router = ScopedRouter(TaskType.OUTFIT_MODIFY)
    payload = workflow.execute(_modify_task())

    if visible_goal:
        review_prompt = llm.calls[1]["user"]
        assert "【局部修改的审校范围】" in review_prompt
        assert "鞋型为运动鞋" in review_prompt and "visible_assessment" in review_prompt
    assert payload["task_type"] == "outfit_modify"
    assert payload["status"] == "completed"
    result = payload["result"]
    assert result["status"] == "completed"
    assert result["alternatives"][0]["item_ids"] == [
        "top-1", "bottom-1", "coat-1", "sneakers-1",
    ]
    assert result["replaced_item_ids"] == ["shoes-1"]
    assert result["locked_item_ids"] == ["top-1", "bottom-1", "coat-1"]
    assert result["target_slot"] == "footwear"
    assert result["current_outfit_id"].startswith("look-")
    assert result["alternatives"][0]["source_outfit_id"] == "outfit-1"
    assert result["current_outfit_id"] != "outfit-1"
    # One Stylist semantic/action turn + one Critic turn.
    assert payload["llm_call_count"] == 3
    intent = payload["agentic_outcome"]["user_intent"]
    assert intent.message == _modify_task().request
    assert intent.requirements == [
        "保留其他单品", "替换鞋履", "新鞋应舒适且为运动鞋",
    ]
    assert "【本轮预取候选】" in llm.calls[0]["user"]
    assert "sneakers-1" in llm.calls[0]["user"]
    assert "【候选生成快速路径】" in llm.calls[0]["user"]
    modify_schema = next(
        tool.input_schema for tool in llm.calls[0]["tools"]
        if tool.name == "modify_outfit"
    )
    assert set(modify_schema["required"]) == {"plan"}
    assert payload["semantic_intent"] == intent.model_dump(mode="json")
    # Single outcome rides agentic_outcome as a dict; the StageCandidate entry
    # carries the final item set.
    assert payload["agentic_outcome"]["status"] == "done"
    assert payload["agentic_outcome"]["candidates"][0]["item_ids"] == [
        "top-1", "bottom-1", "coat-1", "sneakers-1",
    ]
    assert payload["selected_subgraph"] == "agentic_harness"
    assert payload["agents"] == {"harness": "styleforge_harness"}

    # The completed candidate is committed so a later turn can re-anchor on it.
    with database_session(db_dsn) as connection:
        rows = connection.execute(
            "SELECT outfit_id, item_ids_json FROM candidate_outfits"
        ).fetchall()
    assert len(rows) == 1
    assert rows[0]["outfit_id"] == result["alternatives"][0]["outfit_id"]


def test_result_boundary_rejects_delta_outside_authoritative_target_slot() -> None:
    workflow = object.__new__(MultiTaskWorkflow)
    outcome = {
        "semantic_target_slots": ["outerwear"],
        "semantic_required_slots": ["outerwear"],
        "semantic_preserve_slots": [],
        "semantic_item_constraints": [],
        "candidates": [{
            "status": "STAGED",
            "environment_valid": True,
            "item_ids": ["top-1", "bottom-1", "coat-1", "sneakers-1"],
            "review": {
                "approved": True,
                "dimension_scores": dict.fromkeys(
                    ("request_relevance", "request_specificity",
                     "outfit_coordination", "wearability", "freshness"),
                    8,
                ),
            },
        }],
    }

    alternative, reason = workflow._harness_modify_alternative(
        TaskExecutionInput(
            user_id="u",
            request="其他都别动，只换外套。",
            current_outfit_id="outfit-1",
            current_item_ids=["top-1", "bottom-1", "coat-1", "shoes-1"],
        ),
        {
            "outfit_id": "outfit-1",
            "item_ids": ["top-1", "bottom-1", "coat-1", "shoes-1"],
        },
        outcome,
        {
            "top-1": "top",
            "bottom-1": "pants",
            "coat-1": "outwear",
            "shoes-1": "shoes",
            "sneakers-1": "shoes",
        },
    )

    assert alternative is None
    assert reason == "explicit_target_violation"


def test_result_boundary_rejects_implicit_reintroduction_of_removed_item() -> None:
    workflow = object.__new__(MultiTaskWorkflow)
    outcome = {
        "semantic_target_slots": ["footwear"],
        "semantic_required_slots": [],
        "semantic_preserve_slots": [],
        "semantic_item_constraints": [],
        "historically_replaced_item_ids": ["shoes-old"],
        "candidates": [{
            "status": "STAGED",
            "environment_valid": True,
            "item_ids": ["top-1", "bottom-1", "shoes-old"],
            "review": {
                "approved": True,
                "dimension_scores": dict.fromkeys(
                    ("request_relevance", "request_specificity",
                     "outfit_coordination", "wearability", "freshness"),
                    8,
                ),
            },
        }],
    }
    target = {
        "outfit_id": "outfit-v2",
        "item_ids": ["top-1", "bottom-1", "shoes-new"],
    }
    item_types = {
        "top-1": "top",
        "bottom-1": "pants",
        "shoes-old": "shoes",
        "shoes-new": "shoes",
    }

    alternative, reason = workflow._harness_modify_alternative(
        TaskExecutionInput(
            user_id="u",
            request="其他都别动，只换鞋。",
            current_outfit_id="outfit-v2",
            current_item_ids=target["item_ids"],
        ),
        target,
        outcome,
        item_types,
    )

    assert alternative is None
    assert reason == "session_regression"


def test_result_boundary_allows_explicit_revert_to_removed_item() -> None:
    workflow = object.__new__(MultiTaskWorkflow)
    outcome = {
        "semantic_target_slots": ["footwear"],
        "semantic_required_slots": [],
        "semantic_preserve_slots": [],
        "semantic_item_constraints": [],
        "historically_replaced_item_ids": ["shoes-old"],
        "candidates": [{
            "status": "STAGED",
            "environment_valid": True,
            "item_ids": ["top-1", "bottom-1", "shoes-old"],
            "review": {
                "approved": True,
                "dimension_scores": dict.fromkeys(
                    ("request_relevance", "request_specificity",
                     "outfit_coordination", "wearability", "freshness"),
                    8,
                ),
            },
        }],
    }
    target = {
        "outfit_id": "outfit-v2",
        "item_ids": ["top-1", "bottom-1", "shoes-new"],
    }
    item_types = {
        "top-1": "top",
        "bottom-1": "pants",
        "shoes-old": "shoes",
        "shoes-new": "shoes",
    }

    alternative, reason = workflow._harness_modify_alternative(
        TaskExecutionInput(
            user_id="u",
            request="还是换回原来的鞋。",
            current_outfit_id="outfit-v2",
            current_item_ids=target["item_ids"],
        ),
        target,
        outcome,
        item_types,
    )

    assert reason == "ok"
    assert alternative is not None
    assert alternative["added_item_ids"] == ["shoes-old"]


def test_session_regression_is_exposed_as_grounded_clarification() -> None:
    workflow = object.__new__(MultiTaskWorkflow)
    task = TaskExecutionInput(
        user_id="u",
        request="其他都别动，只换鞋。",
        current_outfit_id="outfit-v2",
        current_item_ids=["top-1", "bottom-1", "shoes-new"],
    )
    target = {
        "outfit_id": "outfit-v2",
        "item_ids": ["top-1", "bottom-1", "shoes-new"],
    }
    outcome = {
        "status": "done",
        "semantic_target_slots": ["footwear"],
        "semantic_required_slots": [],
        "semantic_preserve_slots": [],
        "semantic_item_constraints": [],
        "historically_replaced_item_ids": ["shoes-old"],
        "candidates": [{
            "status": "STAGED",
            "environment_valid": True,
            "item_ids": ["top-1", "bottom-1", "shoes-old"],
            "review": {
                "approved": True,
                "dimension_scores": dict.fromkeys(
                    ("request_relevance", "request_specificity",
                     "outfit_coordination", "wearability", "freshness"),
                    8,
                ),
            },
        }],
    }

    result = workflow._agentic_modify_outcome_to_result(
        task,
        target,
        outcome,
        {
            "top-1": "top",
            "bottom-1": "pants",
            "shoes-old": "shoes",
            "shoes-new": "shoes",
        },
    )

    assert result["status"] == "needs_clarification"
    assert result["current_outfit_id"] == "outfit-v2"
    assert "不会被用来换回旧单品" in result["message"]


def test_session_regression_retains_current_outfit_when_goals_are_supported() -> None:
    workflow = object.__new__(MultiTaskWorkflow)
    task = TaskExecutionInput(
        user_id="u",
        request="其他都别动，只换外套。",
        current_outfit_id="outfit-v2",
        current_item_ids=["dress-1", "coat-soft", "shoes-1"],
    )
    target = {
        "outfit_id": "outfit-v2",
        "item_ids": ["dress-1", "coat-soft", "shoes-1"],
    }
    outcome = {
        "status": "done",
        "semantic_target_slots": ["outerwear"],
        "semantic_required_slots": [],
        "semantic_preserve_slots": [],
        "semantic_item_constraints": [],
        "historically_replaced_item_ids": ["coat-hard"],
        "base_fit_goal_support": {
            "all_supported": True,
            "rows": [
                {"source_text": "柔和一点", "supported": True},
                {"source_text": "别搭得太薄", "supported": True},
            ],
        },
        "candidates": [{
            "status": "STAGED",
            "environment_valid": True,
            "item_ids": ["dress-1", "coat-hard", "shoes-1"],
            "review": {
                "approved": True,
                "dimension_scores": dict.fromkeys(
                    ("request_relevance", "request_specificity",
                     "outfit_coordination", "wearability", "freshness"),
                    8,
                ),
            },
        }],
    }

    result = workflow._agentic_modify_outcome_to_result(
        task,
        target,
        outcome,
        {
            "dress-1": "dress",
            "coat-soft": "outwear",
            "coat-hard": "outwear",
            "shoes-1": "shoes",
        },
    )

    assert result["status"] == "completed"
    assert result["delivery_status"] == "retained_satisfied"
    assert result["alternatives"][0]["item_ids"] == target["item_ids"]
    assert result["replaced_item_ids"] == []


def test_session_regression_delivers_partial_when_only_visible_goal_unverified() -> None:
    workflow = object.__new__(MultiTaskWorkflow)
    task = TaskExecutionInput(
        user_id="u",
        request="鞋子得适合久站，外套看着再轻一点。",
        current_outfit_id="outfit-v2",
        current_item_ids=["top-1", "bottom-1", "shoes-new", "coat-new"],
    )
    target = {
        "outfit_id": "outfit-v2",
        "item_ids": ["top-1", "bottom-1", "shoes-new", "coat-new"],
    }
    outcome = {
        "status": "done",
        "semantic_target_slots": ["outerwear"],
        "semantic_required_slots": [],
        "semantic_preserve_slots": [],
        "semantic_item_constraints": [],
        "historically_replaced_item_ids": ["coat-old"],
        "base_fit_goal_support": {
            "all_supported": False,
            "has_unresolved_product": False,
            "rows": [
                {
                    "source_text": "站很久",
                    "supported": True,
                    "evidence": "shoes-new",
                    "evidence_basis": "product_verification",
                },
                {
                    "source_text": "轻一点",
                    "supported": False,
                    "evidence": "",
                    "evidence_basis": "visible_assessment",
                },
            ],
        },
        "candidates": [{
            "status": "STAGED",
            "environment_valid": True,
            "item_ids": ["top-1", "bottom-1", "shoes-new", "coat-old"],
            "review": {
                "approved": True,
                "dimension_scores": dict.fromkeys(
                    ("request_relevance", "request_specificity",
                     "outfit_coordination", "wearability", "freshness"),
                    8,
                ),
            },
        }],
    }

    result = workflow._agentic_modify_outcome_to_result(
        task,
        target,
        outcome,
        {
            "top-1": "top",
            "bottom-1": "pants",
            "shoes-new": "shoes",
            "coat-new": "outwear",
            "coat-old": "outwear",
        },
    )

    assert result["status"] == "completed"
    assert result["delivery_status"] == "degraded_usable"
    assert result["strict_alternative_count"] == 0
    assert result["usable_alternative_count"] == 1
    assert result["alternatives"][0]["item_ids"] == target["item_ids"]
    assert "暂时保留当前搭配" in result["message"]
    assert "已验证满足：站很久" in result["message"]
    assert "现有目录无法验证：轻一点" in result["message"]


def test_session_regression_still_clarifies_when_product_goal_unverified() -> None:
    workflow = object.__new__(MultiTaskWorkflow)
    task = TaskExecutionInput(
        user_id="u",
        request="鞋子得防水，其他都别动。",
        current_outfit_id="outfit-v2",
        current_item_ids=["top-1", "bottom-1", "shoes-new"],
    )
    target = {
        "outfit_id": "outfit-v2",
        "item_ids": ["top-1", "bottom-1", "shoes-new"],
    }
    outcome = {
        "status": "done",
        "semantic_target_slots": ["footwear"],
        "semantic_required_slots": [],
        "semantic_preserve_slots": [],
        "semantic_item_constraints": [],
        "historically_replaced_item_ids": ["shoes-old"],
        "base_fit_goal_support": {
            "all_supported": False,
            "has_unresolved_product": True,
            "rows": [{
                "source_text": "防水",
                "supported": False,
                "evidence": "",
                "evidence_basis": "product_verification",
            }],
        },
        "candidates": [{
            "status": "STAGED",
            "environment_valid": True,
            "item_ids": ["top-1", "bottom-1", "shoes-old"],
            "review": {
                "approved": True,
                "dimension_scores": dict.fromkeys(
                    ("request_relevance", "request_specificity",
                     "outfit_coordination", "wearability", "freshness"),
                    8,
                ),
            },
        }],
    }

    result = workflow._agentic_modify_outcome_to_result(
        task,
        target,
        outcome,
        {
            "top-1": "top",
            "bottom-1": "pants",
            "shoes-new": "shoes",
            "shoes-old": "shoes",
        },
    )

    assert result["status"] == "needs_clarification"
    assert result["current_outfit_id"] == "outfit-v2"
    assert "现有目录仍无法验证：防水" in result["message"]


def test_session_regression_delivers_visible_only_approximation() -> None:
    workflow = object.__new__(MultiTaskWorkflow)
    task = TaskExecutionInput(
        user_id="u",
        request="其他都别动，只换外套。",
        current_outfit_id="outfit-v2",
        current_item_ids=["top-1", "bottom-1", "shoes-1", "coat-new"],
    )
    target = {
        "outfit_id": "outfit-v2",
        "item_ids": ["top-1", "bottom-1", "shoes-1", "coat-new"],
    }
    outcome = {
        "status": "done",
        "semantic_target_slots": ["outerwear"],
        "semantic_required_slots": [],
        "semantic_preserve_slots": [],
        "semantic_item_constraints": [],
        "historically_replaced_item_ids": ["coat-old"],
        "base_fit_goal_support": {
            "all_supported": False,
            "has_unresolved_product": False,
            "rows": [{
                "source_text": "不想身上看着太重",
                "supported": False,
                "evidence": "",
                "evidence_basis": "visible_assessment",
            }],
        },
        "candidates": [{
            "status": "STAGED",
            "environment_valid": True,
            "item_ids": ["top-1", "bottom-1", "shoes-1", "coat-old"],
            "review": {
                "approved": True,
                "dimension_scores": dict.fromkeys(
                    ("request_relevance", "request_specificity",
                     "outfit_coordination", "wearability", "freshness"),
                    8,
                ),
            },
        }],
    }

    result = workflow._agentic_modify_outcome_to_result(
        task,
        target,
        outcome,
        {
            "top-1": "top",
            "bottom-1": "pants",
            "shoes-1": "shoes",
            "coat-new": "outwear",
            "coat-old": "outwear",
        },
    )

    assert result["status"] == "completed"
    assert result["delivery_status"] == "degraded_usable"
    assert result["alternatives"][0]["item_ids"] == target["item_ids"]
    assert "暂时保留当前搭配" in result["message"]
    assert "现有目录无法验证：不想身上看着太重" in result["message"]


def test_base_fit_goal_support_distinguishes_cardigan_from_tailored_blazer() -> None:
    cardigan = make_item(
        "coat-soft", "outwear", "米色柔软针织开衫", "beige",
        features=("warm", "elegant"), description="连衣裙外搭保暖层",
    )
    blazer = make_item(
        "coat-hard", "outwear", "黑色合身西装外套", "black",
        features=("formal", "tailored"), description="正式场合结构化外套",
    )
    goals = [
        {
            "source_text": "柔和一点",
            "goal": "外套观感更柔和",
            "slot": "outerwear",
            "priority": "required",
            "evidence_basis": "visible_assessment",
        },
        {
            "source_text": "别搭得太薄",
            "goal": "整体具备保暖厚度",
            "slot": "outfit",
            "priority": "required",
            "evidence_basis": "visible_assessment",
            "capability": "warmth",
        },
    ]

    cardigan_support = _base_fit_goal_support(
        [cardigan, blazer], ["coat-soft"], goals,
    )
    blazer_support = _base_fit_goal_support(
        [cardigan, blazer], ["coat-hard"], goals,
    )

    assert cardigan_support["all_supported"] is True
    assert blazer_support["all_supported"] is False


def test_base_fit_goal_support_accepts_direct_long_standing_catalog_claim() -> None:
    loafers = make_item(
        "loafers", "shoes", "黑色皮质乐福鞋", "black",
        features=("comfortable", "formal"), description="适合久站的低跟通勤鞋",
    )
    result = _base_fit_goal_support(
        [loafers],
        ["loafers"],
        [{
            "source_text": "明天还得站很久",
            "goal": "整体穿着适合长时间站立",
            "slot": "outfit",
            "priority": "required",
            "evidence_basis": "visible_assessment",
        }],
    )

    assert result["all_supported"] is True


def test_base_fit_goal_support_merges_duplicate_semantic_lanes_by_source() -> None:
    loafers = make_item(
        "loafers", "shoes", "黑色皮质乐福鞋", "black",
        features=("comfortable",), description="适合久站的低跟通勤鞋",
    )
    source = "站很久"
    result = _base_fit_goal_support(
        [loafers],
        ["loafers"],
        [
            {
                "source_text": source,
                "goal": "鞋履适合长时间站立",
                "slot": "footwear",
                "priority": "required",
                "evidence_basis": "product_verification",
                "capability": "comfort",
                "verification_terms": ["久站", "comfort"],
            },
            {
                "source_text": "明天还得站很久",
                "goal": "整体适合长时间站立",
                "slot": "outfit",
                "priority": "required",
                "evidence_basis": "visible_assessment",
            },
        ],
    )

    assert result["all_supported"] is True
    assert result["has_unresolved_product"] is False
    assert result["rows"] == [{
        "source_text": source,
        "supported": True,
        "evidence": "黑色皮质乐福鞋",
        "evidence_basis": "product_verification",
    }]


def test_base_fit_goal_support_prefers_specific_slot_over_outfit_duplicate() -> None:
    blouse = make_item(
        "blouse", "top", "米白真丝衬衫", "ivory",
        features=("formal",), description="轻薄优雅的通勤上衣",
    )
    blazer = make_item(
        "blazer", "outwear", "黑色合身西装外套", "black",
        features=("formal", "tailored"), description="正式场合结构化外套",
    )
    result = _base_fit_goal_support(
        [blouse, blazer],
        ["blouse", "blazer"],
        [
            {
                "source_text": "轻一点的",
                "goal": "外套更轻便",
                "slot": "outerwear",
                "priority": "required",
                "evidence_basis": "visible_assessment",
            },
            {
                "source_text": "我不想身上看着太重",
                "goal": "整体视觉轻盈，不显厚重",
                "slot": "outfit",
                "priority": "required",
                "evidence_basis": "visible_assessment",
            },
        ],
    )

    assert result["all_supported"] is False
    assert result["rows"] == [{
        "source_text": "轻一点的",
        "supported": False,
        "evidence": "",
        "evidence_basis": "visible_assessment",
    }]


def test_empty_modify_candidates_preserve_current_outfit_with_clarification() -> None:
    workflow = object.__new__(MultiTaskWorkflow)
    result = workflow._agentic_modify_outcome_to_result(
        TaskExecutionInput(
            user_id="u",
            request="我不想身上看着太重。",
            current_outfit_id="outfit-v2",
            current_item_ids=["top-1", "bottom-1", "coat-soft"],
        ),
        {
            "outfit_id": "outfit-v2",
            "item_ids": ["top-1", "bottom-1", "coat-soft"],
        },
        {"status": "failed", "candidates": []},
        {
            "top-1": "top",
            "bottom-1": "pants",
            "coat-soft": "outwear",
        },
    )

    assert result["status"] == "needs_clarification"
    assert result["current_outfit_id"] == "outfit-v2"
    assert "已保留上一轮搭配" in result["message"]


def test_execute_agentic_primary_ask_user_not_committed(db_dsn: str) -> None:
    # The Stylist suspends for clarification; the Main Graph's ClarificationNode
    # surfaces the question and nothing is committed.
    initialize_database(db_dsn)
    _seed(db_dsn)
    llm = FakeLlm(
        [
            {
                "decision_summary": "缺合适的鞋",
                "control": "NEED_USER",
                "clarification": {
                    "question": "衣橱里没有黑色皮鞋，换棕色短靴可以吗？",
                    "reason": "无合适皮鞋",
                },
            },
            {"evidence": []},  # memory extraction still runs on a suspended run
        ]
    )
    workflow = _workflow(db_dsn, llm)

    payload = workflow.execute(_modify_task())

    assert payload["status"] == "needs_clarification"
    assert payload["result"]["message"] == "衣橱里没有黑色皮鞋，换棕色短靴可以吗？"
    assert payload["result"]["alternatives"] == []
    assert payload["agentic_outcome"]["status"] == "needs_clarification"
    assert payload["agentic_outcome"]["clarification_question"] == (
        "衣橱里没有黑色皮鞋，换棕色短靴可以吗？"
    )
    assert payload["llm_call_count"] == 2
    with database_session(db_dsn) as connection:
        rows = connection.execute("SELECT COUNT(*) AS n FROM candidate_outfits").fetchone()
    assert rows["n"] == 0


def test_execute_agentic_primary_without_web_capability_still_completes(db_dsn: str) -> None:
    # No TAVILY_API_KEY configured (the default): the search_web tool is not
    # even in the Stylist's catalog (Layer 2 capability filtering), so the chain
    # goes straight to the wardrobe and still completes and commits.
    initialize_database(db_dsn)
    _seed(db_dsn)
    llm = FakeLlm(
        [
            ({"decision_summary": "替换皮鞋", "control": "CONTINUE"}, [_REPLACE_SHOES]),
            {"approved": True, "issues": [], "feedback": "已换成白色运动鞋",
             "dimension_scores": dict.fromkeys(("request_relevance", "request_specificity",
                                                "outfit_coordination", "wearability", "freshness"), 8)},
            {"evidence": []},
        ]
    )
    workflow = _workflow(db_dsn, llm)

    payload = workflow.execute(_modify_task())

    assert payload["status"] == "completed"
    assert payload["llm_call_count"] == 3
    assert payload["agentic_outcome"]["status"] == "done"
    assert payload["result"]["alternatives"][0]["item_ids"] == [
        "top-1", "bottom-1", "coat-1", "sneakers-1",
    ]
    with database_session(db_dsn) as connection:
        rows = connection.execute(
            "SELECT outfit_id FROM candidate_outfits"
        ).fetchall()
    assert len(rows) == 1


def test_execute_agentic_primary_tool_then_ask_user_not_committed(db_dsn: str) -> None:
    # The Stylist grounds on a wardrobe search first, then decides it needs
    # clarification — the tool→NEED_USER transition inside one subgraph run is
    # unaffected and nothing is committed.
    initialize_database(db_dsn)
    _seed(db_dsn)
    llm = FakeLlm(
        [
            (
                {"decision_summary": "找鞋", "control": "CONTINUE"},
                [{"name": "search_wardrobe", "arguments": {"query": "皮鞋"}}],
            ),
            {
                "decision_summary": "缺合适的鞋",
                "control": "NEED_USER",
                "clarification": {
                    "question": "衣橱里没有黑色皮鞋，换棕色短靴可以吗？",
                    "reason": "无合适皮鞋",
                },
            },
            {"evidence": []},
        ]
    )
    workflow = _workflow(db_dsn, llm)

    payload = workflow.execute(_modify_task())

    assert payload["status"] == "needs_clarification"
    assert payload["result"]["message"] == "衣橱里没有黑色皮鞋，换棕色短靴可以吗？"
    assert payload["result"]["alternatives"] == []
    assert payload["agentic_outcome"]["status"] == "needs_clarification"
    assert payload["llm_call_count"] == 3  # semantic route + stylist search + stylist ask
    with database_session(db_dsn) as connection:
        rows = connection.execute("SELECT COUNT(*) AS n FROM candidate_outfits").fetchone()
    assert rows["n"] == 0
