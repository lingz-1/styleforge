from types import SimpleNamespace

import pytest
from styleforge.models.agentic_contract import WebSearchHit, WebSearchResult
from styleforge.models.task import TaskExecutionInput
from styleforge.workflow.task_workflow import MultiTaskWorkflow
from tests.test_semantic_slot_requirements import _environment


def test_web_hits_distinguish_no_search_empty_and_recovery():
    env = _environment()
    assert env.web_search_has_hits is None
    env.search_web("规则")
    assert env.web_search_has_hits is False
    env.web_search_provider = SimpleNamespace(
        search=lambda q: WebSearchResult(results=[WebSearchHit(title="公告")])
    )
    env.search_web("活动")
    assert env.web_search_has_hits is True
    env.web_search_provider = SimpleNamespace(search=lambda q: WebSearchResult())
    env.search_web("更多信息")
    assert env.web_search_has_hits is True


@pytest.mark.parametrize(
    "request_text,hits,gap",
    [
        ("查一下观众提示，再给我一套", False, True),
        ("结合当地天气、活动信息推荐", False, True),
        ("联网查询活动规则再搭配", False, True),
        ("请查询演唱会入场规则", False, True),
        ("不需要再联网查询活动规则", False, False),
        ("无需查询场馆要求，只按衣橱搭配", False, False),
        ("查一下天气，推荐穿搭", False, False),
        ("看看我的衣柜", False, False),
        ("查一下观众提示", True, False),
        ("查一下观众提示", None, False),
    ],
)
def test_lookup_gap_keeps_verified_outfit(request_text, hits, gap):
    env = _environment()
    workflow = object.__new__(MultiTaskWorkflow)
    ids = ["top-1", "bottom-1", "shoe-1", "bag"]
    candidate = dict(
        item_ids=ids,
        status="STAGED",
        environment_valid=True,
        outfit=env.snapshot_outfit("candidate", ids),
    )
    result = workflow._agentic_recommend_to_result(
        TaskExecutionInput(user_id="u", request=request_text, max_results=1),
        {"status": "done", "web_search_has_hits": hits, "candidates": [candidate]},
        {i.item_id: i.item_type for i in env.wardrobe_items},
    )
    structured = result["structured_result"]
    assert structured["delivery_status"] == "strict"
    assert structured["available_outfit_count"] == 1
    assert structured["satisfaction_status"] == (
        "partially_satisfied" if gap else "fully_satisfied"
    )
    assert bool(structured["unmet_constraints"]) == gap
    assert ("联网检索未获得" in result["message"]) == gap
