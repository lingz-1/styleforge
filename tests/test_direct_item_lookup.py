import pytest
from styleforge.orchestration.semantic_router import LlmTaskRouter
from styleforge.orchestration.item_lookup import Lookup, lookup_subject, build_lookup
from styleforge.services.item_lookup import lookup_items, grouped_lookup
from tests.helpers import make_item
from tests.llm.fake_llm import FakeLlm


def spec(exclude=True):
    return {
        "category": "shoes",
        "facets": [{"source": "黑色", "field": "color", "value": "black", "exclude": exclude}],
    }


def test_search_no_negated_word():
    r = LlmTaskRouter(FakeLlm([spec()])).route("请从我的衣橱里找出鞋子不要黑色")
    assert r.route.task_type.value == "wardrobe_lookup"
    assert r.route.extracted["retrieval_query"] == "shoes"
    pool = [
        make_item("a", "shoes", "sneakers", "black"),
        make_item("b", "shoes", "loafers", "brown"),
        make_item("c", "top", "shirt", "brown"),
        make_item("d", "shoes", "boots", "unknown"),
    ]
    assert lookup_items(Lookup.model_validate(spec()), pool, None, None)[0] == ["b"]
    assert lookup_items(Lookup.model_validate(spec()), pool[:1], None, None)[0] == []


@pytest.mark.parametrize(
    "q",
    [
        "那件黑色外套怎么搭配",
        "请从我的衣橱里找出黑鞋再帮我搭配",
        "请从我的衣橱里找出风衣，另外分析衣橱缺口",
    ],
)
def test_do_not_steal_styling(q):
    assert not lookup_subject(q)


def test_failed_parse_falls_back_safely():
    for q, expected in [("鞋子不要黑色", "unknown"), ("黑色鞋子", "wardrobe_lookup")]:
        r = LlmTaskRouter(FakeLlm([{}, {}])).route("请从我的衣橱里找出" + q)
        assert r.route.task_type.value == expected
        assert r.llm_usage["logical_calls"] == 2


def test_lookup_provenance():
    with pytest.raises(ValueError):
        build_lookup("白鞋", spec(False))
    with pytest.raises(ValueError):
        build_lookup("黑色鞋子", spec())


def test_lookup_session(db_dsn):
    from styleforge.repositories.database import database_session, initialize_database
    from styleforge.repositories.catalog_repository import upsert_items
    from styleforge.repositories.wardrobe_repository import add_items
    from styleforge.workflow.task_workflow import MultiTaskWorkflow
    from styleforge.models.task import TaskExecutionInput
    from pathlib import Path

    initialize_database(db_dsn)
    with database_session(db_dsn) as c:
        upsert_items(
            c,
            [make_item("a", "shoes", "boots", "black"), make_item("b", "shoes", "boots", "black")],
            "lookup",
        )
        add_items(c, "u", ["a"])
        add_items(c, "v", ["b"])
    llm = FakeLlm([spec(False)])
    worker = MultiTaskWorkflow(
        database_path=db_dsn,
        knowledge_root=Path("knowledge"),
        llm_client=llm,
        semantic_router=LlmTaskRouter(llm),
    )
    res = worker.execute(TaskExecutionInput(user_id="u", request="请从我的衣橱里找出黑色鞋子"))
    assert [i["item_id"] for i in res["result"]["items"]] == ["a"]
    assert res["status"] == "completed"
    assert res["result"]["items"] == res["result"]["exact_items"]
    assert not res["result"]["similar_items"]


def test_grouped_evidence():
    query = Lookup.model_validate(
        {
            "category": "bag",
            "facets": [
                {"field": "color", "source": "红色", "value": "red", "exclude": False},
                {"field": "material", "source": "帆布", "value": "canvas", "exclude": False},
                {"field": "subtype", "source": "手拿包", "value": "clutch", "exclude": False},
            ],
        }
    )
    items = [
        make_item(str(i), "bag", name, "unknown")
        for i, name in enumerate(
            ["red canvas clutch", "red leather clutch", "red clutch", "red faux canvas clutch"]
        )
    ]
    a, b, _ = grouped_lookup(query, items, None, None)
    assert [x["item_id"] for x in a] == ["0"]
    assert {x["item_id"]: x["conditions"][1]["state"] for x in b} == {
        "1": "different",
        "2": "unknown",
        "3": "unknown",
    }
    assert a[0]["conditions"][1]["source"] == "title"


def test_title_conflicts_and_exclusions():
    pool = [
        make_item(str(i), "shoes", name, "unknown")
        for i, name in enumerate(
            ["Off-White sneakers", "black white sneakers", "black boots", "red sandals"]
        )
    ]
    a, b, _ = grouped_lookup(Lookup.model_validate(spec()), pool, None, None)
    assert [x["item_id"] for x in a] == ["3"]
    assert "2" not in {x["item_id"] for x in b}
