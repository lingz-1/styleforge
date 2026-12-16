from datetime import date
from types import SimpleNamespace

from styleforge.agentic.context.grounding import GroundingResolver
from styleforge.agentic.agents.research.graph import _event_tools
from styleforge.agentic.batch_recommendation import BatchRecommendationRunner
from styleforge.tools.extension_validation import _sanitize_gap_result


def test_cross_candidate_request_stays_out_of_individual_review():
    from styleforge.agentic.outfit_review import review_requirements
    state = {"request":"下午去答辩，想正式些，几套别都像同一身。",
             "semantic_fit_goals":[{"source_text":"几套别都像同一身"}]}
    assert review_requirements(state) == ["下午去答辩，想正式些。"]
    assert review_requirements({"request":"三套都不要裙子"}) == ["三套都不要裙子"]


def test_single_layer_evidence():
    from styleforge.services.item_evidence import item_fact_text
    item = SimpleNamespace(item_id="a", item_type="top", name="shirt", color="white",
                           structure=SimpleNamespace(allowed_layers=["base"]))
    assert "allowed_layers=base |" in item_fact_text(item)


def test_date_and_destination():
    resolver = GroundingResolver(today_provider=lambda: date(2026,12,15))
    ctx = resolver.resolve("12月16日上午从广州到北京南站，下车去见客户")
    assert (ctx.explicit_date,ctx.destination_city)==("2026-12-16","北京")
    assert resolver.resolve("1月5号去杭州").explicit_date=="2027-01-05"
    assert not resolver.resolve("2月31日去广州").explicit_date


def test_public_tools_require_permission():
    request="12月19日在北京参加冬日读书会"
    state=dict(request=request,grounding_context=dict(decision="ready",explicit_date="2026-12-19",destination_city="北京"))
    tools={"get_weather","search_web"}
    assert {r["name"] for r in _event_tools(state,tools)}==tools
    assert not _event_tools(state,set())
    assert not _event_tools(dict(state,request=request+"，不用联网"),tools)


def test_rain_gap_shopping_decision():
    analysis = SimpleNamespace(resolved_target={},facts={"scenario_gaps":[{"id":"scenario:rain:spare"}]})
    summary=_sanitize_gap_result(analysis,{})["summary"]
    assert "雨衣" in summary and "不用再买" in summary and "如果" in summary


def test_third_outfit_alternative(monkeypatch):
    def choice(top,bottom,quality):
        items=[SimpleNamespace(item_id=uid,item_type=kind) for uid,kind in [(top,'top'),(bottom,'pants')]]
        return dict(outfit=SimpleNamespace(items=items),quality=quality,review={"approved":True})
    monkeypatch.setattr(BatchRecommendationRunner,"_candidate_quality",staticmethod(lambda row,*a,**kw:row['quality']))
    rows=[choice("shirt","jeans",9),choice("shirt","skirt",8),choice("shirt","pants",7.9),choice("tee","denim",7.8)]
    assert BatchRecommendationRunner._select_candidate_set(rows,3)[2] is rows[3]
    rows[3]['quality']=5
    assert BatchRecommendationRunner._select_candidate_set(rows,3)[2] is rows[2]
