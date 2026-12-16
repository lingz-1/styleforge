from styleforge.agentic.batch_recommendation import BatchRecommendationRunner
from styleforge.agentic.environment import Environment
from styleforge.agentic.event_guidance import EventGuidance
from styleforge.agentic.slate_diversity import clothing_profile, clothing_similarity, plan_cores, rank_slot
from styleforge.models.agentic_contract import EnvironmentFacts
from tests.helpers import make_item
from tests.test_agentic_batch_recommendation import _selection_entry


def test_dress_code_is_not_a_color_or_footwear_requirement():
    from styleforge.agentic.event_guidance import event_guidance

    event = event_guidance({"research_evidence": {
        "theme_elements": ["Black Tie 正式晚宴", "silver"],
        "restrictions": ["Black Tie"],
        "sources": [{"kind":"web","snippet":"Black Tie"}],
    }})
    assert event.colors == ("silver",)
    formal = [make_item("d", "dress", "Evening gown"), make_item("s", "shoes", "Heels")]
    casual = [make_item("c", "dress", "Day dress"), make_item("p", "shoes", "Pumps")]
    cores = [casual, formal]
    BatchRecommendationRunner._rank_event_cores(cores, event)
    assert cores[0] == formal


def test_global_color_preference_does_not_require_an_item_slot():
    from styleforge.orchestration.semantic_router import LlmTaskRouter, _move_outfit_color_preference
    from tests.test_agentic_batch_recommendation import FakeLlm

    request = "不太想穿粉色，怎么搭？"
    constraint = dict(slot="outfit", source_text="不太想穿粉色", include_any=[], exclude_any=["pink","粉色"])
    payload = dict(task_type="outfit_recommend", required_slots=[], item_constraints=[constraint])
    llm = FakeLlm([payload])
    route = LlmTaskRouter(llm, max_attempts=1).route(request).route
    assert route.extracted["fit_goals"][0]["source_text"] == constraint["source_text"]
    assert not route.extracted.get("required_slots")
    assert not route.extracted.get("item_constraints")
    assert _move_outfit_color_preference(payload, "随便搭配") is payload
    constraint["exclude_any"] = ["blue"]
    assert _move_outfit_color_preference(payload, request) is payload


def test_theme_and_neutral_channels_reach_beyond_semantic_top_k():
    pool = [make_item(str(i), "top", "Shirt", "pink") for i in range(50)]
    pool += [make_item("s", "top", "Shirt", "silver")]
    pool += [make_item("b", "top", "Shirt", "black"), make_item("w", "top", "Top", "white")]
    chosen = rank_slot(pool, 4, [], [], EventGuidance(colors=("pink", "silver")))
    assert {i.color for i in chosen} == {"pink", "silver", "black", "white"}
    assert len(rank_slot(pool[:5], 4, [], [], EventGuidance(colors=("pink",)))) == 4


def test_weather_breaks_quality_ties_without_overriding_pins_or_approval():
    long = _selection_entry("long", 8, rank=1)
    short = _selection_entry("short", 8, rank=2)
    long["outfit"].items = [make_item("a", "dress", "Maxi dress")]
    short["outfit"].items = [make_item("b", "dress", "Midi dress")]
    select = BatchRecommendationRunner._select_candidate_set
    entries = [long, short]
    assert select(entries, 1)[0] is long
    assert select(entries, 1, rain_forecast=True)[0] is short
    assert select(entries, 1, rain_forecast=True, fixed_ids=("a",))[0] is long
    short["review"]["approved"] = False
    assert select(entries, 1, rain_forecast=True)[0] is long


def test_reservations_stay_visible_without_duplicates():
    pool = [make_item(str(i), "outwear", "Coat", "black") for i in range(30)]
    result = rank_slot(pool, 3, ["25", "25", "29"], [pool[0]], EventGuidance())
    assert [i.item_id for i in result[:2]] == ["25", "29"]
    assert len({i.item_id for i in result} | {"0"}) == 4


def test_direction_selection_changes_main_garment_before_shoes():
    dresses = [make_item(f"d{i}", "dress", "Dress", hue)
               for i, hue in enumerate(["white", "red", "navy"])]
    shoes = [make_item(f"s{i}", "shoes", "Shoes") for i in range(4)]
    cores = [[dress, shoe] for dress in dresses for shoe in shoes]
    assert len({c[0].item_id for c in plan_cores(cores, 3)}) == 3
    assert len(plan_cores(cores[:4], 3)) == 1
    assert clothing_similarity(clothing_profile(cores[0], ("d0",)),
                               clothing_profile(cores[1], ("d0",))) == 0


def test_fixed_item_and_slot_filter_survive_planning():
    env = Environment(connection=None, facts=EnvironmentFacts(), wardrobe_items=[
        make_item("tee", "top", "Top"), make_item("dress", "dress", "Dress"),
        make_item("skirt", "skirt", "Skirt"), make_item("pants", "pants", "Pants"),
        make_item("shoe", "shoes", "Shoes")])
    runner = BatchRecommendationRunner(runtime=None, environment=env)
    state = {"request":"帮我搭配", "fixed_item_ids":["tee"], "semantic_required_slots":["bottom"]}
    state["environment_facts"] = runner._expanded_candidate_facts(state)
    rows = runner._diverse_core_blueprints(state, 3)
    assert len(rows) == 2 and all("tee" in r and "dress" not in r for r in rows)


def test_final_diversity_is_bounded_and_travel_preserves_reuse(monkeypatch):
    env = Environment(connection=None, facts=EnvironmentFacts(), wardrobe_items=[
        make_item("top", "top", "Top"), make_item("pants", "pants", "Pants"),
        make_item("dress", "dress", "Dress"), make_item("a", "shoes", "Sneakers"),
        make_item("b", "shoes", "Boots")])
    entries = []
    for name, ids, score in [("first", ["top","pants","a"], 9),
                             ("repeat", ["top","pants","b"], 8.8),
                             ("other", ["dress","b"], 8.6)]:
        entry = _selection_entry(name, 8)
        entry.update(outfit=env.snapshot_outfit(name, ids), test_score=score)
        entries.append(entry)
    cls = BatchRecommendationRunner
    monkeypatch.setattr(cls, "_candidate_quality", staticmethod(lambda e,*a,**kw:e["test_score"]))
    assert cls._select_candidate_set(entries, 2)[1] is entries[2]
    assert cls._select_candidate_set(entries, 2, request="城市旅行")[1] is entries[1]
    assert cls._select_candidate_set(entries, 2, prefer_reuse=True)[1] is entries[1]
    entries[2]["test_score"] = 7
    assert cls._select_candidate_set(entries, 2)[1] is entries[1]
