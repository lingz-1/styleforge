from styleforge.models.agent_tasks import Agent1TaskOutput
from styleforge.orchestration.task_router import TaskType
from styleforge.tools.extension_validation import _validate_style_advice
from styleforge.models.task import TaskExecutionInput
from styleforge.orchestration.task_router import TaskRoute
from styleforge.services.wardrobe_retrieval import WardrobeRetrievalOutcome
from styleforge.tools import extension_analysis
from tests.helpers import make_item


def _facts():
    cards = [{"item_id": uid, "item_type": kind} for uid, kind in
             [("top", "top"), ("bottom", "pants"), ("shoe", "shoes"), ("dress", "dress")]]
    return Agent1TaskOutput(task_type=TaskType.STYLE_ADVICE, intent_summary="提供搭配",
                            candidate_item_ids=[card["item_id"] for card in cards],
                            facts={"style_wardrobe_items": cards, "style_outfit_structurally_possible": True})


def test_style_requires_an_executable_example_when_structure_is_available():
    result = {"status": "completed", "wardrobe_matches": [{"item_id": "top"}]}
    assert any("完整搭配" in issue for issue in _validate_style_advice(_facts(), result))
    result["sample_outfits"] = [{"item_ids": ["top", "bottom", "shoe"]}]
    assert _validate_style_advice(_facts(), result) == []
    result["sample_outfits"] = [{"item_ids": ["dress", "shoe"]}]
    assert _validate_style_advice(_facts(), result) == []


def test_style_rejects_unknown_duplicate_and_incomplete_examples():
    for ids in (["top", "bottom"], ["dress", "other"], ["dress", "shoe", "shoe"]):
        result = {"status": "completed", "wardrobe_matches": [{"item_id": "top"}],
                  "sample_outfits": [{"item_ids": ids}]}
        assert _validate_style_advice(_facts(), result)


def test_style_does_not_fabricate_examples_for_a_structurally_sparse_wardrobe():
    facts = _facts()
    facts.facts["style_outfit_structurally_possible"] = False
    assert _validate_style_advice(facts, {"status": "completed", "wardrobe_matches": [{"item_id": "top"}]}) == []


def test_semantic_reranking_never_exposes_discarded_knowledge_match(monkeypatch):
    wardrobe = [make_item("discarded", "top", "Discarded old match")]
    wardrobe.extend(make_item(f"top-{index}", "top", f"Relevant shirt {index}")
                    for index in range(12))
    wardrobe.extend([make_item("pants", "pants"), make_item("shoe", "shoes")])
    monkeypatch.setattr(extension_analysis, "_knowledge_matches", lambda *args: [
        {"item_id": "discarded", "name": "Discarded old match"},
        {"item_id": "top-0", "name": "Stale name", "knowledge_match_score": 5},
    ])

    class Knowledge:
        def search(self, *args, **kwargs):
            return [], []

    class Semantic:
        def search(self, query, items, **kwargs):
            assert query == "minimal work outfit"
            return WardrobeRetrievalOutcome(
                item_ids=[item.item_id for item in items], matched=len(items),
                final_scores={item.item_id: (0 if item.item_id == "discarded" else 1)
                                           for item in items},
                semantic_available=True, mode="hybrid",
            )

    route = TaskRoute(TaskType.STYLE_ADVICE, "style_advice_subgraph", 1,
                      "llm_semantic_route:style_advice", (),
                      {"retrieval_query": "minimal work outfit"})
    output = extension_analysis._analyze_style_or_item(
        TaskExecutionInput(user_id="u", request="简约通勤怎么穿"), route,
        wardrobe, Knowledge(), wardrobe_retriever=Semantic(),
    )
    allowed = set(output.candidate_item_ids)
    assert "discarded" not in allowed
    for field in ("wardrobe_matches", "style_wardrobe_items"):
        assert all(card["item_id"] in allowed for card in output.facts[field])
        assert all(card["name"] != "Stale name" for card in output.facts[field])
    assert output.facts["wardrobe_matches"][0]["knowledge_match_score"] == 5
