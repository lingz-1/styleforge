"""Current semantic-routing boundaries for multi-turn sessions.

State reduction and interruption ownership are covered in
``test_task_session_state.py``. These tests only exercise the workflow-facing
route contract and deliberately avoid the retired per-candidate recommendation
loop.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from styleforge.llm.client import LlmUnavailable
from styleforge.models.task import TaskExecutionInput
from styleforge.orchestration.task_router import TaskType
from styleforge.repositories.database import initialize_database
from styleforge.workflow.task_workflow import MultiTaskWorkflow
from tests.helpers import ExplicitSemanticRouter


def _workflow(database_path: str) -> MultiTaskWorkflow:
    return MultiTaskWorkflow(
        database_path=database_path,
        knowledge_root=Path("knowledge"),
        llm_client=None,
        semantic_router=ExplicitSemanticRouter(TaskType.OUTFIT_RECOMMEND),
    )


def test_follow_up_without_session_stays_recommend(db_dsn: str) -> None:
    initialize_database(db_dsn)
    route = _workflow(db_dsn)._route_with_session(
        TaskExecutionInput(user_id="u", request="更正式一点"), None
    )
    assert route.task_type == TaskType.OUTFIT_RECOMMEND


def test_fresh_scene_with_session_is_not_forced_to_modify(db_dsn: str) -> None:
    initialize_database(db_dsn)
    session_context = {
        "current_outfit_id": "outfit-1",
        "current_item_ids": ["top-1", "bottom-1", "coat-1", "shoes-1"],
    }
    route = _workflow(db_dsn)._route_with_session(
        TaskExecutionInput(
            user_id="u",
            request="对了，下周婚礼穿什么，帮我重新看看",
        ),
        session_context,
    )
    assert route.task_type == TaskType.OUTFIT_RECOMMEND


def test_empty_session_context_stays_recommend(db_dsn: str) -> None:
    initialize_database(db_dsn)
    route = _workflow(db_dsn)._route_with_session(
        TaskExecutionInput(user_id="u", request="更正式一点"),
        {"current_outfit_id": "", "current_item_ids": []},
    )
    assert route.task_type == TaskType.OUTFIT_RECOMMEND


def test_explicit_locked_outfit_slot_adjustment_routes_to_modify(db_dsn: str) -> None:
    initialize_database(db_dsn)
    route = _workflow(db_dsn)._route_with_session(
        TaskExecutionInput(
            user_id="u",
            request="其他都不变，鞋换成运动鞋",
            current_outfit_id="outfit-1",
            current_item_ids=["top-1", "bottom-1", "shoes-1"],
        ),
        None,
    )
    assert route.task_type == TaskType.OUTFIT_MODIFY
    assert route.reason == "hybrid_route:locked_outfit_slot_adjustment"


def test_no_llm_fails_before_fabricating_a_result_or_memory(db_dsn: str) -> None:
    initialize_database(db_dsn)
    workflow = MultiTaskWorkflow(
        database_path=db_dsn,
        knowledge_root=Path("knowledge"),
        llm_client=None,
    )
    with pytest.raises(LlmUnavailable, match="semantic routing requires an LLM client"):
        workflow.execute(TaskExecutionInput(user_id="u", request="帮我搭一套通勤的"))
