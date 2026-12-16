from styleforge.agentic.batch_recommendation import BatchRecommendationRunner
from styleforge.agentic.environment import Environment
from styleforge.agentic.event_guidance import event_guidance
from styleforge.agentic.outfit_review import review_requirements
from styleforge.models.agentic_contract import EnvironmentFacts
from styleforge.orchestration.semantic_router import LlmTaskRouter
from styleforge.orchestration.semantic_constraints import item_satisfies_constraints
from tests.helpers import make_item
from tests.test_agentic_batch_recommendation import FakeLlm


def test_forecast_rain_is_soft_and_default_locations_are_ignored():
    from types import SimpleNamespace
    from styleforge.agentic.batch_recommendation import _rain_forecast, _weather_penalty
    from styleforge.tools.weather.schemas import WeatherFacts

    weather = WeatherFacts(status="available", precipitation_probability_percent=70)
    env = SimpleNamespace(last_weather_facts=weather)
    assert _rain_forecast(env)
    weather.default_applied = True
    assert not _rain_forecast(env)
    weather.default_applied = False
    weather.precipitation_probability_percent = 10
    weather.condition = "无雨"
    assert not _rain_forecast(env)
    weather.condition = "阴转小雨"
    assert _rain_forecast(env)
    maxi = make_item("a", "dress", "Maxi dress")
    mini = make_item("b", "dress", "Mini-dress")
    assert _weather_penalty(maxi, False, True) > 0
    assert _weather_penalty(mini, True, False) > 0
    assert not _weather_penalty(maxi, True, False)
    assert not _weather_penalty(mini, False, True)
    sandals = make_item("s", "shoes", "Open toe sandals")
    assert _weather_penalty(sandals, True, True) > 0
    assert not _weather_penalty(sandals, False, False)


def test_optional_category_absence_does_not_exclude_all_accessories():
    llm = FakeLlm([{"task_type": "outfit_recommend", "required_slots": [], "item_constraints": []}])
    route = LlmTaskRouter(llm).route("大家都戴帽子，我没帽子怎么穿啊？").route
    constraints = route.extracted["item_constraints"]
    assert not item_satisfies_constraints(make_item("h", "hats", "Panama"), constraints)
    assert item_satisfies_constraints(make_item("r", "jewellery", "Ring"), constraints)
    assert "accessory" not in route.extracted["required_slots"]


def test_event_color_recall_before_shortlist_cut():
    items = [make_item(f"p{i}", "bag", "Handbag", color="pink") for i in range(40)]
    items.append(make_item("s", "bag", "Clutch", color="silver"))
    env = Environment(connection=None, wardrobe_items=items, facts=EnvironmentFacts())
    env.request_relevance_scores = {i.item_id: 1.0 for i in items[:-1]}
    state = {"request":"这次不太想穿粉色", "research_evidence":{"theme_elements":["粉色","银色"]}}
    assert event_guidance(state).colors == ("silver",)
    facts = BatchRecommendationRunner(runtime=None, environment=env)._expanded_candidate_facts(state)
    assert facts.request_candidates[0].item_id == "s"
    assert len(facts.request_candidates) <= 32


def test_mobility_reserves_an_alternative_to_formal_heels():
    items = [make_item(str(i), "shoes", "High heel pumps") for i in range(20)]
    items.append(make_item("low", "shoes", "Black ballet flats"))
    env = Environment(connection=None, wardrobe_items=items, facts=EnvironmentFacts())
    env.request_relevance_scores = {i.item_id: 1.0 for i in items[:-1]}
    facts = BatchRecommendationRunner(runtime=None, environment=env)._expanded_candidate_facts(
        {"request": "舞会要跳舞，怎么穿正式又好活动？",
         "research_evidence": {"restrictions": ["Black Tie"], "sources": [{"kind":"web","snippet":"Black Tie"}]}}
    )
    assert "low" in {i.item_id for i in facts.request_candidates}


def test_event_palette_is_review_context_only():
    state = {"request": "不想穿粉色，怎么穿才有演唱会的感觉？"}
    original = review_requirements(state)
    assert not event_guidance(state).review_hint()
    state["research_evidence"] = {"theme_elements": ["粉色", "银色"]}
    hint = event_guidance(state).review_hint()
    assert "silver" in hint and "pink" not in hint
    assert review_requirements(state) == original


def test_black_tie_requires_corroboration_and_preserves_alternatives():
    data = {"restrictions":["苏格兰裙或 Black Tie"], "sources":[]}
    state = {"request":"晚宴怎么穿", "research_evidence": data}
    assert not event_guidance(state).black_tie
    data["sources"] = [{"kind":"web","snippet":"苏格兰裙或 Black Tie"}]
    assert event_guidance(state).kilt_option
    assert "任选" in review_requirements(state)[-1]
    assert "普通商务装" in event_guidance(state).outfit_advice("平时见客户那套能穿吗？")
    assert not event_guidance(state).outfit_advice("下班去晚宴")
    data["sources"][0]["snippet"] = "Black Tie Optional"
    assert not event_guidance(state).black_tie
    assert not event_guidance(state).outfit_advice("平时见客户那套能穿吗？")
