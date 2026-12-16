from styleforge.agentic.agents.research.graph import _event_tools
from styleforge.agentic.agents.extension.item_review import _select_quality_preserving_diversity
from styleforge.agentic.context.grounding import _extract_activity, _extract_date_expression
from styleforge.models.task_session import reduce_task_session
from styleforge.tools.extension_analysis import _scenario_gap_requirements
from styleforge.tools.extension_validation import _sanitize_gap_result
from types import SimpleNamespace
from pathlib import Path
from styleforge.knowledge.retriever import KnowledgeRetriever


def test_fan_guidance_is_searchable_and_contains_no_assumed_artist_color():
    evidence, entries = KnowledgeRetriever(Path("knowledge")).search(
        "演唱会应援穿搭 场内外叠穿 久站", kind="style")
    assert entries[0]["id"] == "style-fan-support"
    assert any("应援色" in e.content for e in evidence)


def test_named_concert_uses_only_permitted_tools_and_public_fields():
    text = "2027年2月10日上午在杭州奥体中心看周深演唱会，散场时降温。我的衣服很少"
    day, approx = _extract_date_expression(text)
    assert day == "2027-02-10" and not approx
    activity = _extract_activity(text)
    assert activity == "观看《周深》"
    state = dict(request=text, loaded_skills=["fan_support_outfit"],
                 grounding_context=dict(decision="ready", destination_city="杭州",
                                        explicit_date=day, activity=activity))
    names = {"load_skill", "search_knowledge", "search_web", "get_weather"}
    calls = _event_tools(state, names)
    assert {t["name"] for t in calls} == names
    assert calls[-1]["arguments"]["date_expression"] == day
    assert "我的衣服" not in str(calls)
    assert not _event_tools(state, set())
    assert len(_event_tools({**state, "request": text+"不要联网"}, names)) == 2
    assert not _event_tools({**state, "request": "去吃饭"}, names)


def test_item_session_remembers_only_same_anchor():
    def turn(anchor, previous=None):
        result = dict(anchor_item={"item_id":anchor}, sample_outfits=[{"item_ids":[anchor,"shoe"]}])
        return reduce_task_session(previous,dict(task_type="item_advice",status="completed",result=result),
                                   request="继续搭这件",fallback_max_results=1)
    first = turn("dress")
    assert first.recent_item_looks == [["dress","shoe"]]
    second = turn("coat", {"active_task_state": first.model_dump(mode="json")})
    assert second.recent_item_looks == [["coat","shoe"]]


def test_item_diversity_prefers_new_support_and_fresh_history():
    cards = {k:{"item_type":kind} for k,kind in zip("dabxy",["dress","outwear","outwear","shoes","shoes"])}
    ranked = [(i,dict(item_ids=list(ids),outfit_id=ids,review_status="approved",score=90-i))
              for i,ids in enumerate(["dax","day","dby"])]
    def pick(history):
        return [row["outfit_id"] for row in _select_quality_preserving_diversity(
            ranked,target=2,cards=cards,anchor_id="d",requested_scenarios=[],recent_looks=history)]
    assert pick([])==["dax","dby"]
    assert pick([list("dax")])[0]=="dby"
    for _, row in ranked:
        row["review_assessment"] = {"protocol_status":"valid","constraint_status":"satisfied"}
    ranked[-1][1]["review_status"] = "rejected"
    def next_look():
        return _select_quality_preserving_diversity(ranked, target=1, cards=cards, anchor_id="d",
            requested_scenarios=[], recent_looks=[list("dax")])[0]["outfit_id"]
    assert next_look() == "dby"
    ranked[-1][1]["review_assessment"]["constraint_status"] = "violated"
    assert next_look() == "day"


def test_gap_decisions_distinguish_capacity_and_unknown_warmth():
    for request,expected in [("一周通勤轮换","换洗"),("冬季保暖","保暖层"),("周末社交","不用急着买")]:
        facts = dict(slot_counts={"top":1,"bottom":1,"footwear":1,"outerwear":1},
                     scenario_gaps=_scenario_gap_requirements(request))
        row = _sanitize_gap_result(SimpleNamespace(facts=facts,resolved_target={}),{"summary":"全库槽位"})
        assert expected in row["summary"] and row["gap_count"]==0
