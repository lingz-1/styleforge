"""Deterministic Environment: facts freezing, draft mutation, legality gate.

The Environment supplies facts and executes tools; it never decides what the
user wants. This test pins: build_facts grounding (active outfit / selected
item / weather / memory), the fallback to stored candidate outfits, search
top-K capping, modify_outfit full-state validation (FAIL leaves the draft
untouched), and check_environment surfacing UNKNOWN structures.

The environment holds a live connection, so the tests use a fixture that keeps
``database_session`` open for the whole test rather than closing it early.
"""

from __future__ import annotations


import json
from datetime import datetime, timezone
from typing import Any, Iterator

import pytest

from styleforge.agentic.environment import (
    Draft,
    Environment,
    build_facts,
    resolve_active_outfit,
)
from styleforge.agentic.gates.environment import make_environment_gate
from styleforge.models.agentic_contract import (
    BodyRegion,
    EnvironmentFacts,
    GarmentLayer,
    ItemSnapshot,
    ModifyOp,
    ModifyPlan,
    Placement,
)
from styleforge.models.context import (
    ContextPack,
    EnvironmentContext,
    RequestContext,
    UserContext,
)
from styleforge.models.task import TaskExecutionInput
from styleforge.repositories.catalog_repository import upsert_items
from styleforge.repositories.database import database_session, initialize_database
from styleforge.repositories.wardrobe_repository import add_items, list_items

from tests.helpers import make_item


def test_prefetch_semantic_candidates_survive_category_balancing():
    from styleforge.services.wardrobe_retrieval import WardrobeRetrievalOutcome

    items = [make_item(f"top-{i}", "top", "White shirt") for i in range(12)]
    items += [make_item("bottom", "pants", "Pants"), make_item("shoe", "shoes", "Shoes")]
    calls = []

    class Retriever:
        def search(self, query, _items, **_kwargs):
            calls.append(query)
            return WardrobeRetrievalOutcome(
                item_ids=["top-11", "outside"], matched=14, mode="semantic", semantic_available=True,
                final_scores={"top-11": 1.0, "bottom": .8, "shoe": .7, "outside": 2.0},
            )

    environment = Environment(None, items, EnvironmentFacts(), wardrobe_retriever=Retriever())
    candidates = environment.prefetch_request_candidates("给我搭配", semantic_query="summer casual", limit=5,
                                                        infer_visual_colors=False)
    assert calls == ["summer casual"]
    ids = [item.item_id for item in candidates]
    assert ids[0] == "top-11" and {"bottom", "shoe"} <= set(ids)
    assert "outside" not in ids and len(ids) == len(set(ids)) == 5


def test_structured_prefetch_filters_constraints_and_retrieves_each_slot():
    from styleforge.services.wardrobe_retrieval import WardrobeRetrievalOutcome

    items = [
        make_item("dress", "dress", "Navy midi dress", "navy"),
        make_item("loafer", "shoes", "Padded leather loafer", "black"),
        make_item("heel", "shoes", "Stiletto high heel", "red"),
        make_item("coat", "outwear", "Tailored wool coat", "gray"),
        make_item("bag", "bag", "Structured handbag", "black"),
    ]
    calls: list[tuple[list[str], list[list[str]]]] = []

    class Retriever:
        def search_many(self, queries, groups, **_kwargs):
            calls.append(
                (
                    list(queries),
                    [[str(item.item_id) for item in group] for group in groups],
                )
            )
            return [
                WardrobeRetrievalOutcome(
                    item_ids=[str(item.item_id) for item in group],
                    matched=len(group),
                    mode="semantic",
                    semantic_available=True,
                    final_scores={str(item.item_id): 1.0 for item in group},
                )
                for group in groups
            ]

    environment = Environment(None, items, EnvironmentFacts(), wardrobe_retriever=Retriever())
    candidates = environment.prefetch_request_candidates(
        "基于这条裙子搭配三套通勤造型，不要细高跟",
        semantic_query="professional office dinner",
        exclude_ids={"dress"},
        required_slots=["footwear", "outerwear"],
        item_constraints=[{
            "slot": "footwear",
            "source_text": "不要细高跟",
            "include_any": [],
            "exclude_any": ["stiletto"],
        }],
        look_briefs=[
            {"brief_id": "look-1", "retrieval_query": "minimal tailoring"},
            {"brief_id": "look-2", "retrieval_query": "soft neutral layers"},
            {"brief_id": "look-3", "retrieval_query": "modern contrast"},
        ],
        anchor_item_ids=["dress"],
        limit=4,
        infer_visual_colors=False,
    )

    ids = [item.item_id for item in candidates]
    assert "dress" not in ids and "heel" not in ids
    assert {"loafer", "coat"} <= set(ids)
    assert len(calls) == 1
    queries, groups = calls[0]
    assert len(queries) == len(groups) == 10
    assert queries[0] == "professional office dinner"
    assert all("compatible with dress navy Navy midi dress" in query for query in queries[1:])
    assert all("dress" not in group and "heel" not in group for group in groups)
    assert environment.wardrobe_search_diagnostics[-1]["structured_prefetch"]["direction_count"] == 3


def test_structured_prefetch_reserves_catalog_verified_candidates_before_truncation():
    from styleforge.services.wardrobe_retrieval import WardrobeRetrievalOutcome

    items = [
        make_item("plain-shoe", "shoes", "Plain Oxford"),
        make_item("thin-coat", "outwear", "Light Jacket"),
        make_item("top", "top", "Knit Top"),
        make_item("bottom", "pants", "Straight Pants"),
        make_item(
            "walking-shoe", "shoes", "Walking Shoe", description="Cushioned walking support."
        ),
        make_item(
            "warm-coat", "outwear", "Winter Coat", description="Insulated warm wool coat."
        ),
    ]

    class Retriever:
        def search_many(self, queries, groups, **_kwargs):
            return [
                WardrobeRetrievalOutcome(
                    item_ids=[str(group[0].item_id)] if group else [],
                    matched=len(group),
                    mode="semantic",
                    semantic_available=True,
                    final_scores={
                        str(item.item_id): 1.0 - (index * 0.1)
                        for index, item in enumerate(group)
                    },
                )
                for group in groups
            ]

    goals = [
        {
            "slot": "footwear",
            "source_text": "适合长时间步行",
            "goal": "鞋履有缓震支撑",
            "priority": "required",
            "evidence_basis": "product_verification",
            "verification_terms": ["cushioned", "walking support"],
        },
        {
            "slot": "outerwear",
            "source_text": "适合寒冷天气",
            "goal": "外套有保暖证据",
            "priority": "required",
            "evidence_basis": "product_verification",
            "verification_terms": ["insulated", "warm wool"],
        },
    ]
    environment = Environment(None, items, EnvironmentFacts(), wardrobe_retriever=Retriever())

    candidates = environment.prefetch_request_candidates(
        "寒冷城市步行",
        semantic_query="cold city walking",
        fit_goals=goals,
        limit=4,
        infer_visual_colors=False,
    )

    ids = [item.item_id for item in candidates]
    assert ids[:2] == ["walking-shoe", "warm-coat"]
    diagnostic = environment.wardrobe_search_diagnostics[-1]["structured_prefetch"]
    assert diagnostic["product_evidence"]["pinned_item_ids"] == [
        "walking-shoe", "warm-coat"
    ]
    assert diagnostic["product_evidence"]["unresolved_requirement_ids"] == []


def test_structured_prefetch_does_not_treat_evidence_query_score_as_scene_relevance():
    from styleforge.services.wardrobe_retrieval import WardrobeRetrievalOutcome

    items = [
        make_item(
            "scene-shoe", "shoes", "Minimal Walking Oxford", description="Cushioned insole."
        ),
        make_item(
            "dense-shoe", "shoes", "Technical Trainer", description="Comfort cushioned support."
        ),
        make_item("top", "top", "Knit Top"),
        make_item("bottom", "pants", "Straight Pants"),
    ]

    class Retriever:
        def search_many(self, queries, groups, **_kwargs):
            outcomes = []
            for index, group in enumerate(groups):
                scores = {str(item.item_id): 0.1 for item in group}
                if index == 1:
                    scores.update({"dense-shoe": 1.0, "scene-shoe": 0.2})
                else:
                    scores.update({"dense-shoe": 0.2, "scene-shoe": 0.9})
                outcomes.append(WardrobeRetrievalOutcome(
                    item_ids=[str(item.item_id) for item in group],
                    matched=len(group),
                    mode="semantic",
                    semantic_available=True,
                    final_scores=scores,
                ))
            return outcomes

    goal = {
        "slot": "footwear",
        "source_text": "适合长时间步行",
        "goal": "鞋履有缓震支撑",
        "priority": "required",
        "evidence_basis": "product_verification",
        "verification_terms": ["cushioned", "support"],
    }
    environment = Environment(None, items, EnvironmentFacts(), wardrobe_retriever=Retriever())

    candidates = environment.prefetch_request_candidates(
        "冬季市集步行",
        semantic_query="neutral winter market walking",
        fit_goals=[goal],
        limit=4,
        infer_visual_colors=False,
    )

    assert [item.item_id for item in candidates[:2]] == ["scene-shoe", "dense-shoe"]
    assert environment.request_relevance_scores["scene-shoe"] == 0.9
    assert environment.request_relevance_scores["dense-shoe"] == 0.2
    diagnostic = environment.wardrobe_search_diagnostics[-1]["structured_prefetch"]
    assert diagnostic["product_evidence"]["evidence_search_scored_count"] >= 2


def test_search_wardrobe_supports_explicit_slot_anchor_and_exclusions():
    from styleforge.services.wardrobe_retrieval import WardrobeRetrievalOutcome

    items = [
        make_item("dress", "dress", "Navy dress", "navy"),
        make_item("loafer", "shoes", "Black loafer", "black"),
        make_item("heel", "shoes", "Red heel", "red"),
        make_item("coat", "outwear", "Gray coat", "gray"),
    ]
    captured: dict[str, Any] = {}

    class Retriever:
        def search_many(self, queries, groups, **_kwargs):
            captured["queries"] = list(queries)
            captured["groups"] = [[str(item.item_id) for item in group] for group in groups]
            return [WardrobeRetrievalOutcome(
                item_ids=[str(item.item_id) for item in groups[0]],
                matched=len(groups[0]),
                mode="semantic",
                semantic_available=True,
                final_scores={str(item.item_id): 1.0 for item in groups[0]},
            )]

    environment = Environment(None, items, EnvironmentFacts(), wardrobe_retriever=Retriever())
    result = environment.search_wardrobe(
        "comfortable office",
        slot="footwear",
        anchor_item_ids=["dress"],
        exclude_item_ids=["heel"],
    )

    assert [item.item_id for item in result.results] == ["loafer"]
    assert captured["groups"] == [["loafer"]]
    assert "compatible with dress navy Navy dress" in captured["queries"][0]
    assert result.diagnostics["explicit_slot"] == "footwear"
    assert result.diagnostics["anchor_item_ids"] == ["dress"]


def _seed(database_path: str) -> None:
    items = [
        make_item(
            "shirt_a",
            "top",
            "White shirt",
            "white",
            features=("minimal",),
            description="Tailored office shirt in breathable cotton.",
        ),
        make_item("pants_b", "pants", "Black trousers", "black"),
        make_item("boots_c", "shoes", "Brown boots", "brown"),
        make_item("sneakers_d", "shoes", "White sneakers", "white"),
        make_item("coat_e", "outwear", "Gray coat", "gray"),
        make_item("bag_f", "bag", "Black bag", "black"),
        make_item("cape_x", "cape", "Long cape", "navy"),  # UNKNOWN type
    ]
    with database_session(database_path) as connection:
        upsert_items(connection, items, "test")
        add_items(connection, "u", [item.item_id for item in items])


@pytest.fixture()
def seeded_conn(db_dsn: str) -> Iterator[Any]:
    """An initialized schema with a live connection kept open for the test."""
    initialize_database(db_dsn)
    _seed(db_dsn)
    with database_session(db_dsn) as connection:
        yield connection


def _context_pack() -> ContextPack:
    return ContextPack(
        request_context=RequestContext(
            original_request="换双鞋",
            task_type="OUTFIT_MODIFY",
            route_reason="test",
            route_confidence=1.0,
        ),
        user_context=UserContext(
            user_id="u",
            preferences={"memory_profile": {"style": "极简"}},
        ),
        environment_context=EnvironmentContext(weather={"summary": "sunny", "temp": 20}),
    )


def _input(**overrides) -> TaskExecutionInput:
    base = dict(
        user_id="u",
        request="换双鞋",
        current_outfit_id="o1",
        current_item_ids=["shirt_a", "pants_b", "boots_c"],
    )
    base.update(overrides)
    return TaskExecutionInput(**base)


def _env(connection: Any, task_input: TaskExecutionInput) -> Environment:
    wardrobe_items = list_items(connection, task_input.user_id)
    facts = build_facts(connection, task_input, _context_pack(), wardrobe_items)
    return Environment(connection, wardrobe_items, facts)


# ── build_facts ──────────────────────────────────────────────────────


def test_build_facts_grounds_active_outfit_and_selected_item(seeded_conn: Any) -> None:
    env = _env(seeded_conn, _input(selected_item_id="shirt_a"))
    facts = env.facts

    assert facts.interaction.active_outfit_id == "o1"
    assert facts.interaction.selected_item_id == "shirt_a"
    assert facts.active_outfit is not None
    assert facts.active_outfit.outfit_id == "o1"
    assert facts.active_outfit.item_ids == ["shirt_a", "pants_b", "boots_c"]
    assert len(facts.active_outfit.items) == 3
    assert facts.selected_item is not None
    assert facts.selected_item.item_id == "shirt_a"
    assert facts.selected_item.item_type == "top"
    assert facts.selected_item.description == "Tailored office shirt in breathable cotton."
    assert facts.selected_item.features == ["minimal"]
    assert facts.selected_item.feature_sources["catalog"] == ["minimal"]
    assert facts.active_outfit.items[0].description == facts.selected_item.description
    assert facts.active_outfit.items[0].features == ["minimal"]
    assert facts.weather == {"summary": "sunny", "temp": 20}
    assert facts.memory_profile == {"style": "极简"}


def test_build_facts_normalises_list_memory_profile(seeded_conn: Any) -> None:
    """Real users carry preference evidence as a *list* (list_preferences);
    the program boundary must snapshot it into the dict the contract expects
    instead of tripping EnvironmentFacts validation."""
    evidence = [
        {"preference_id": 97, "preference": "不喜欢运动鞋", "created_at": "2026-08-17T00:00:00+00:00"},
        {"preference_id": 98, "preference": "偏好深色系", "created_at": "2026-08-17T00:00:00+00:00"},
    ]
    pack = ContextPack(
        request_context=RequestContext(
            original_request="换双鞋",
            task_type="OUTFIT_MODIFY",
            route_reason="test",
            route_confidence=1.0,
        ),
        user_context=UserContext(
            user_id="u",
            preferences={"memory_profile": evidence},
        ),
        environment_context=EnvironmentContext(weather={"summary": "sunny", "temp": 20}),
    )
    wardrobe_items = list_items(seeded_conn, "u")
    facts = build_facts(seeded_conn, _input(), pack, wardrobe_items)

    assert facts.memory_profile == {"preferences": evidence}


def test_selected_anchor_and_active_outfit_share_visual_facts(seeded_conn: Any) -> None:
    attributes = {"vision_analysis": {"attributes": {
        "primary_color": "blue", "description": "蓝色长袖衬衫", "confidence": .95}}}
    seeded_conn.execute("UPDATE catalog_items SET color = 'unknown', attributes_json = %s WHERE item_id = %s",
                        (json.dumps(attributes, ensure_ascii=False), "shirt_a"))
    facts = _env(seeded_conn, _input(selected_item_id="shirt_a")).facts
    assert facts.selected_item.visual_description == "蓝色长袖衬衫"
    assert facts.selected_item.color == "blue"
    assert facts.active_outfit.items[0].visual_description == facts.selected_item.visual_description


def test_build_facts_empty_memory_profile_stays_dict(seeded_conn: Any) -> None:
    """An empty list (no memories yet) must not produce a broken dict."""
    pack = ContextPack(
        request_context=RequestContext(
            original_request="换双鞋",
            task_type="OUTFIT_MODIFY",
            route_reason="test",
            route_confidence=1.0,
        ),
        user_context=UserContext(user_id="u", preferences={"memory_profile": []}),
        environment_context=EnvironmentContext(weather={"summary": "sunny", "temp": 20}),
    )
    wardrobe_items = list_items(seeded_conn, "u")
    facts = build_facts(seeded_conn, _input(), pack, wardrobe_items)

    assert facts.memory_profile == {}


def test_build_facts_wardrobe_summary_counts_by_type(seeded_conn: Any) -> None:
    facts = _env(seeded_conn, _input()).facts
    assert facts.wardrobe_summary["top"]["count"] == 1
    assert facts.wardrobe_summary["shoes"]["count"] == 2
    assert set(facts.wardrobe_summary["shoes"]["sample_colors"]) == {"brown", "white"}


def test_resolve_active_outfit_falls_back_to_stored_candidate(seeded_conn: Any) -> None:
    now = datetime.now(timezone.utc).isoformat()
    seeded_conn.execute(
        """
        INSERT INTO styling_runs (run_id, user_id, status, task_spec_json, created_at)
        VALUES (%s, %s, %s, %s, %s)
        """,
        ("r_hist", "u", "completed", "{}", now),
    )
    seeded_conn.execute(
        """
        INSERT INTO candidate_outfits
        (run_id, outfit_id, rank, score, hard_valid, item_ids_json, score_details_json)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        (
            "r_hist",
            "o_hist",
            1,
            0.8,
            1,
            json.dumps(["shirt_a", "pants_b", "boots_c"]),
            "{}",
        ),
    )
    # No item_ids travel with the request — only an outfit_id.
    task_input = _input(current_item_ids=[], current_outfit_id="o_hist")
    active = resolve_active_outfit(seeded_conn, task_input, _context_pack())

    assert active is not None
    assert active.outfit_id == "o_hist"
    assert active.item_ids == ["shirt_a", "pants_b", "boots_c"]
    assert len(active.items) == 3


def test_visible_outfits_are_recent_completed_candidates(seeded_conn: Any) -> None:
    now = datetime.now(timezone.utc).isoformat()
    seeded_conn.execute(
        """
        INSERT INTO styling_runs (run_id, user_id, status, task_spec_json, created_at)
        VALUES (%s, %s, %s, %s, %s)
        """,
        ("r_recent", "u", "completed", "{}", now),
    )
    seeded_conn.execute(
        """
        INSERT INTO candidate_outfits
        (run_id, outfit_id, rank, score, hard_valid, item_ids_json, score_details_json)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        (
            "r_recent",
            "o_recent",
            1,
            0.9,
            1,
            json.dumps(["shirt_a", "pants_b", "boots_c"]),
            "{}",
        ),
    )
    facts = _env(seeded_conn, _input()).facts
    assert any(o.outfit_id == "o_recent" for o in facts.visible_outfits)


# ── tools ────────────────────────────────────────────────────────────


def _draft_from_active(seeded_conn: Any) -> tuple[Environment, Draft]:
    env = _env(seeded_conn, _input())
    draft = Draft(outfit=env.facts.active_outfit, layers={})
    return env, draft


def test_search_wardrobe_matches_and_caps_at_top_k(seeded_conn: Any) -> None:
    env, _ = _draft_from_active(seeded_conn)
    env.search_limit = 1  # hard cap

    result = env.search_wardrobe("shoes")
    assert result.matched == 2  # boots_c + sneakers_d
    assert len(result.results) == 1  # capped at top-K
    assert result.results[0].item_type == "shoes"


def test_prefetch_preserves_description_without_promoting_derived_features() -> None:
    item = make_item(
        "air-max",
        "shoes",
        "Nike Air Max trainer",
        "white",
        description="Lightweight running shoe with cushioning and a grippy outsole.",
    )
    environment = Environment(None, [item], EnvironmentFacts())

    candidates = environment.prefetch_request_candidates("训练鞋")

    assert len(candidates) == 1
    assert candidates[0].description == item.description
    assert candidates[0].features == []
    assert candidates[0].feature_sources["catalog"] == []


def test_search_wardrobe_empty_is_a_fact(seeded_conn: Any) -> None:
    env, _ = _draft_from_active(seeded_conn)
    result = env.search_wardrobe("sombrero")
    assert result.matched == 0
    assert result.results == []


def test_snapshot_outfit_uses_exact_ids_and_rejects_unknown(seeded_conn: Any) -> None:
    env, _ = _draft_from_active(seeded_conn)

    snapshot = env.snapshot_outfit("latest", ["shirt_a", "pants_b", "sneakers_d"])

    assert snapshot.outfit_id == "latest"
    assert snapshot.item_ids == ["shirt_a", "pants_b", "sneakers_d"]
    assert [item.item_id for item in snapshot.items] == snapshot.item_ids
    with pytest.raises(ValueError, match="outside the active wardrobe"):
        env.snapshot_outfit("broken", ["shirt_a", "not-owned"])


def test_modify_outfit_add_conflict_is_rejected_and_draft_untouched(seeded_conn: Any) -> None:
    env, draft = _draft_from_active(seeded_conn)
    before_ids = list(draft.outfit.item_ids)
    plan = ModifyPlan(
        ops=[
            ModifyOp(
                action="add",
                item_id="sneakers_d",
                placement=Placement(region=BodyRegion.feet, layer=GarmentLayer.base),
            )
        ]
    )
    next_draft, issues = env.modify_outfit(draft, plan)
    assert next_draft is None
    assert issues  # two pairs of shoes conflict
    assert draft.outfit.item_ids == before_ids  # untouched


def test_modify_outfit_add_without_placement_is_filled_from_structure(seeded_conn: Any) -> None:
    # A real model may omit placement entirely. The environment derives region
    # from the garment type and layer from its effective (lowest) layer.
    env, draft = _draft_from_active(seeded_conn)
    plan = ModifyPlan(
        ops=[
            ModifyOp(action="add", item_id="sneakers_d"),
            ModifyOp(action="remove", item_id="boots_c"),
        ]
    )
    next_draft, issues = env.modify_outfit(draft, plan)
    assert issues == []
    assert next_draft is not None
    assert "sneakers_d" in next_draft.outfit.item_ids
    assert next_draft.layers["sneakers_d"] is GarmentLayer.base  # feet garment


def test_modify_outfit_add_accessory_is_legal(seeded_conn: Any) -> None:
    env, draft = _draft_from_active(seeded_conn)
    plan = ModifyPlan(
        ops=[
            ModifyOp(
                action="add",
                item_id="bag_f",
                placement=Placement(region=BodyRegion.accessory, layer=GarmentLayer.base),
            )
        ]
    )
    next_draft, issues = env.modify_outfit(draft, plan)
    assert issues == []
    assert next_draft is not None
    assert "bag_f" in next_draft.outfit.item_ids
    assert len(next_draft.outfit.items) == 4


def test_modify_outfit_replace_is_legal(seeded_conn: Any) -> None:
    env, draft = _draft_from_active(seeded_conn)
    plan = ModifyPlan(
        ops=[
            ModifyOp(
                action="replace",
                item_id="boots_c",
                replacement_item_id="sneakers_d",
                placement=Placement(region=BodyRegion.feet, layer=GarmentLayer.base),
            )
        ]
    )
    next_draft, issues = env.modify_outfit(draft, plan)
    assert issues == []
    assert next_draft is not None
    assert "boots_c" not in next_draft.outfit.item_ids
    assert "sneakers_d" in next_draft.outfit.item_ids


def test_modify_outfit_remove_missing_is_rejected(seeded_conn: Any) -> None:
    env, draft = _draft_from_active(seeded_conn)
    plan = ModifyPlan(ops=[ModifyOp(action="remove", item_id="ghost_item")])
    next_draft, issues = env.modify_outfit(draft, plan)
    assert next_draft is None
    assert "ghost_item" in issues[0]


def test_modify_outfit_illegal_placement_is_rejected(seeded_conn: Any) -> None:
    env, draft = _draft_from_active(seeded_conn)
    plan = ModifyPlan(
        ops=[
            ModifyOp(
                action="add",
                item_id="coat_e",
                placement=Placement(region=BodyRegion.lower_body, layer=GarmentLayer.base),
            )
        ]
    )
    next_draft, issues = env.modify_outfit(draft, plan)
    assert next_draft is None
    assert issues


def test_modify_outfit_add_from_outside_wardrobe_is_rejected(seeded_conn: Any) -> None:
    env, draft = _draft_from_active(seeded_conn)
    plan = ModifyPlan(
        ops=[
            ModifyOp(
                action="add",
                item_id="not-in-wardrobe",
                placement=Placement(region=BodyRegion.feet, layer=GarmentLayer.base),
            )
        ]
    )
    next_draft, issues = env.modify_outfit(draft, plan)
    assert next_draft is None
    assert "not-in-wardrobe" in issues[0]


def test_modify_outfit_rejects_known_catalog_item_not_owned_by_user(
    seeded_conn: Any,
) -> None:
    catalog_only = make_item(
        "catalog-only-shoes", "shoes", "Catalog-only shoes", "white"
    )
    upsert_items(seeded_conn, [catalog_only], "test")
    env, draft = _draft_from_active(seeded_conn)
    plan = ModifyPlan(
        ops=[
            ModifyOp(
                action="replace",
                item_id="boots_c",
                replacement_item_id="catalog-only-shoes",
                placement=Placement(
                    region=BodyRegion.feet,
                    layer=GarmentLayer.base,
                ),
            )
        ]
    )

    next_draft, issues = env.modify_outfit(draft, plan)

    assert next_draft is None
    assert "衣橱中不存在" in issues[0]
    assert "catalog-only-shoes" in issues[0]


def test_check_environment_rejects_item_outside_current_user_wardrobe(
    seeded_conn: Any,
) -> None:
    env, draft = _draft_from_active(seeded_conn)
    outside = ItemSnapshot(
        item_id="other-user-shoes",
        item_type="shoes",
        name="Other user's shoes",
        structure=draft.outfit.items[-1].structure,
    )
    draft = Draft(
        outfit=draft.outfit.model_copy(
            update={
                "item_ids": ["shirt_a", "pants_b", "other-user-shoes"],
                "items": [draft.outfit.items[0], draft.outfit.items[1], outside],
            }
        ),
        layers={"other-user-shoes": GarmentLayer.base},
    )

    result = env.check_environment(draft)

    assert result.valid is False
    assert any("other-user-shoes" in issue for issue in result.issues)
    assert any("不属于当前用户衣橱" in issue for issue in result.issues)


def test_check_environment_surfaces_unknown_structures(seeded_conn: Any) -> None:
    env, draft = _draft_from_active(seeded_conn)
    # A candidate containing an UNKNOWN-type item: structure is unknown, not a
    # (region,layer) conflict — but it IS surfaced to the Agent as an issue.
    unknown = ItemSnapshot(item_id="cape_x", item_type="cape", name="Long cape")
    draft = Draft(
        outfit=draft.outfit.model_copy(
            update={
                "item_ids": draft.outfit.item_ids + ["cape_x"],
                "items": list(draft.outfit.items) + [unknown],
            }
        ),
        layers={},
    )
    result = env.check_environment(draft)
    assert result.valid is False
    assert any("cape_x" in issue for issue in result.issues)


# ── search_web (web search beyond the wardrobe) ──────────────────────


def test_search_web_without_provider_degrades(seeded_conn: Any) -> None:
    # No provider is the default: the tool must not crash, it returns an
    # "unconfigured" fact the Agent works around.
    env, _ = _draft_from_active(seeded_conn)
    result = env.search_web("海边度假穿什么")

    assert result.available is False
    assert "未配置" in result.error
    assert result.results == []


def test_search_web_delegates_to_provider(seeded_conn: Any) -> None:
    from styleforge.models.agentic_contract import WebSearchHit, WebSearchResult

    class StubProvider:
        def __init__(self) -> None:
            self.queries: list[str] = []

        def search(self, query: str) -> WebSearchResult:
            self.queries.append(query)
            return WebSearchResult(
                query=query,
                results=[WebSearchHit(title="快干材质更适合海边", content="建议速干短裤", url="u")],
            )

    stub = StubProvider()
    env, _ = _draft_from_active(seeded_conn)
    env.web_search_provider = stub
    result = env.search_web(" 海边度假穿什么 ")

    assert stub.queries == ["海边度假穿什么"]  # trimmed at the boundary
    assert result.available is True
    assert result.results[0].title == "快干材质更适合海边"


# ── Environment Gate (Main-Graph node over check_environment) ────────


def test_environment_gate_rejects_missing_and_empty_drafts(seeded_conn: Any) -> None:
    env, _ = _draft_from_active(seeded_conn)
    gate = make_environment_gate(env)

    missing = gate({"working_draft": None})
    assert missing["environment_valid"] is False

    # An empty draft is "physically valid" to check_environment but is not a
    # usable candidate — the gate must bounce it back to the Stylist to replan
    # instead of letting an empty outfit reach the Critic and get staged.
    empty = Draft(outfit=env.facts.active_outfit.model_copy(update={"item_ids": [], "items": []}), layers={})
    bounced = gate({"working_draft": empty})
    assert bounced["environment_valid"] is False
    assert "候选为空" in bounced["gate_feedback"]


def test_environment_gate_passes_a_valid_draft_and_rejects_conflicts(seeded_conn: Any) -> None:
    env, draft = _draft_from_active(seeded_conn)
    gate = make_environment_gate(env)

    assert gate({"working_draft": draft})["environment_valid"] is True

    # Two different exclusive garments claiming the same (upper_body, base)
    # cell: the gate must bounce the candidate back instead of passing it.
    top = draft.outfit.items[0]  # shirt_a
    conflicted = Draft(
        outfit=draft.outfit.model_copy(
            update={
                "item_ids": ["shirt_a", "shirt_a2"],
                "items": [top, top.model_copy(update={"item_id": "shirt_a2"})],
            }
        ),
        layers={"shirt_a": GarmentLayer.base, "shirt_a2": GarmentLayer.base},
    )
    result = gate({"working_draft": conflicted})
    assert result["environment_valid"] is False
    assert "冲突" in result["gate_feedback"]


def test_environment_gate_rejects_a_noop_modify(seeded_conn: Any) -> None:
    env, draft = _draft_from_active(seeded_conn)
    gate = make_environment_gate(env)

    result = gate(
        {
            "task_type": "outfit_modify",
            "request": "换一双鞋",
            "base_draft": draft,
            "working_draft": draft,
        }
    )

    assert result["environment_valid"] is False
    assert result["intent_constraint_failed"] is True
    assert "至少需要改变一件" in result["gate_feedback"]


def test_environment_gate_rejects_unrequested_slot_changes(seeded_conn: Any) -> None:
    env, draft = _draft_from_active(seeded_conn)
    gate = make_environment_gate(env)
    changed, issues = env.modify_outfit(
        draft,
        ModifyPlan(
            ops=[ModifyOp(
                action="replace",
                item_id="boots_c",
                replacement_item_id="sneakers_d",
            )],
        ),
    )
    assert issues == []
    assert changed is not None

    result = gate(
        {
            "task_type": "outfit_modify",
            "request": "只换外套，鞋别动",
            "base_draft": draft,
            "working_draft": changed,
        }
    )

    assert result["environment_valid"] is False
    assert result["intent_constraint_failed"] is True
    assert "未要求变化" in result["intent_constraint_issues"][0]


def test_environment_gate_requires_grounded_whole_look_color_change(seeded_conn: Any) -> None:
    env, draft = _draft_from_active(seeded_conn)
    gate = make_environment_gate(env)
    changed, issues = env.modify_outfit(
        draft,
        ModifyPlan(
            ops=[ModifyOp(
                action="replace",
                item_id="boots_c",
                replacement_item_id="sneakers_d",
            )],
        ),
    )
    assert issues == []
    assert changed is not None

    result = gate(
        {
            "task_type": "outfit_modify",
            "request": "算了，整体改成蓝色系吧。",
            "base_draft": draft,
            "working_draft": changed,
        }
    )

    assert result["environment_valid"] is False
    assert result["intent_constraint_failed"] is True
    assert "blue色系" in result["intent_constraint_issues"][0]
