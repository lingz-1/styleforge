from copy import deepcopy
from dataclasses import replace
from uuid import UUID

import pytest

from styleforge.agentic.batch_recommendation import BatchRecommendationRunner, _cold_fill_layers
from styleforge.agentic.environment import Draft, Environment
from styleforge.models.agentic_contract import EnvironmentFacts, OutfitSnapshot
from styleforge.services.catalog_attributes import visible_sleeve_length
from styleforge.tools.weather.schemas import WeatherFacts
from styleforge.agentic.context.structured_context import StructuredContext, expand_card_references
from styleforge.models.agentic_contract import ItemSnapshot
from styleforge.services.requirement_evidence import (
    ProductEvidenceRuntimeContext,
    build_candidate_evidence_matrix,
    select_product_evidence_candidates,
    visible_product_evidence,
)
from tests.helpers import make_item
from tests.test_structured_context import runtime, state


def test_cold_fill_requires_explicit_apply(monkeypatch):
    monkeypatch.setenv("STYLEFORGE_STRUCTURED_CONTEXT", "apply")
    monkeypatch.delenv("STYLEFORGE_COLD_FILL", raising=False)
    assert not StructuredContext().cold_fill
    monkeypatch.setenv("STYLEFORGE_COLD_FILL", "true")
    assert StructuredContext().cold_fill
    for mode in ("off", "shadow"):
        monkeypatch.setenv("STYLEFORGE_STRUCTURED_CONTEXT", mode)
        assert not StructuredContext().cold_fill


def test_cold_fill_respects_pins_and_falls_back_without_evidence():
    short = replace(
        make_item("a", "outerwear", "puffer"), attributes={"sleeve_length": "three-quarter"}
    )
    unknown = make_item("b", "outerwear", "coat")
    weak = [short, unknown]
    assert _cold_fill_layers(weak, set(), set()) is weak
    long = replace(unknown, attributes={"sleeve_length": "long"})
    visible = make_item("c", "outerwear", "长袖棉服")
    layers = [short, long, visible]
    assert _cold_fill_layers(layers, {"a"}, {"c"}) == [short]
    assert _cold_fill_layers(layers, set(), {"c"}) == [visible, long]
    assert layers == [short, long, visible]


@pytest.mark.parametrize(
    "confidence, expected", [(0.7, "three-quarter"), (0.69, ""), ("bad", ""), (None, "")]
)
def test_photo_sleeve_confidence(confidence, expected):
    attrs = {"sleeve_length": "three-quarter", "confidence": confidence}
    assert visible_sleeve_length(attrs) == expected
    assert visible_sleeve_length({"vision_analysis": {"attributes": attrs}}) == expected


def test_cold_fill_small_closet_preserves_valid_count(monkeypatch):
    monkeypatch.setenv("STYLEFORGE_COLD_FILL", "true")
    items = [
        make_item("top", "top", "Wool sweater"),
        make_item("pants", "pants", "Wool trousers"),
        make_item("shoe", "shoes", "Boots"),
        make_item("warm", "outwear", "Puffer jacket"),
        make_item("other", "outwear", "Wool coat"),
    ]
    env = Environment(None, items, EnvironmentFacts())
    env.last_weather_facts = WeatherFacts(status="available", temperature_min_c=4)
    runner = BatchRecommendationRunner(runtime(monkeypatch, "apply"), env)
    inputs = {"request": "晚上看演出", "base_draft": Draft(outfit=OutfitSnapshot(outfit_id="base"))}
    rows = runner._deterministic_fill(inputs, [], target=2, enforce_core_diversity=False)
    assert len(rows) == 2
    assert {tuple(sorted(row["item_ids"])) for row in rows} == {
        tuple(sorted(("top", "pants", "shoe", layer))) for layer in ("warm", "other")
    }


@pytest.mark.parametrize(
    "request_text,expected",
    [
        ("能层叠穿脱，推荐一套", True),
        ("方便分层穿搭", True),
        ("不想叠穿，推荐一套", False),
        ("有层叠设计的裙子", False),
    ],
)
def test_warm_weather_layers(monkeypatch, request_text, expected):
    monkeypatch.setenv("STYLEFORGE_LAYERING", "true")
    items = [
        make_item("top", "top", "shirt"),
        make_item("pants", "pants", "jeans"),
        make_item("shoe", "shoes", "sneakers"),
        make_item("thick", "outwear", "padded parka"),
        make_item("light", "outwear", "linen blazer"),
    ]
    env = Environment(None, items, EnvironmentFacts())
    env.last_weather_facts = WeatherFacts(status="available", temperature_min_c=21)
    runner = BatchRecommendationRunner(runtime(monkeypatch, "apply"), env)
    inputs = {"request": request_text, "base_draft": Draft(outfit=OutfitSnapshot(outfit_id="base"))}
    rows = runner._deterministic_fill(inputs, [], target=1, enforce_core_diversity=False)
    assert ("light" in rows[0]["item_ids"]) is expected
    assert "thick" not in rows[0]["item_ids"]


def revision():
    s = state()
    items = s["environment_facts"].request_candidates
    items[0] = ItemSnapshot(item_id=items[0].item_id, item_type="shoes")
    items[1] = ItemSnapshot(item_id=items[1].item_id, item_type="shoes")
    ids = [item.item_id for item in items]
    s.update(
        batch_instruction="只修订鞋子",
        fixed_item_ids=[ids[4]],
        batch_revision_context={
            "needed_count": 1,
            "attempted_item_sets": [[ids[3]]],
            "targets": [
                {
                    "item_ids": [ids[0], ids[2]],
                    "preserve_item_ids_by_slot": {"top": [ids[2]]},
                    "replacements": [{"slot": "footwear", "goal": "缓震"}],
                }
            ],
        },
    )
    return s, ids


def test_revision_limits_cards_without_mutating_state(monkeypatch):
    monkeypatch.setenv("STYLEFORGE_REVISION_FOCUS", "true")
    s, ids = revision()
    initial = deepcopy(s)
    baseline = runtime(monkeypatch, "off").assemble_bundle("stylist_batch", s)
    shadow = runtime(monkeypatch, "shadow")
    assert shadow.assemble_bundle("stylist_batch", s) == baseline
    assert shadow.structured_context.rows[-1]["cards_after"] == 5
    r = runtime(monkeypatch)
    bundle = r.assemble_bundle("stylist_batch", s)
    text = expand_card_references(bundle)
    assert all(uid in text for uid in ids[:5])
    assert all(uid not in text for uid in ids[5:])
    assert r.structured_context.rows[-1]["projection_selected"]
    assert s == initial


def test_feedback_uses_same_aliases_without_rewriting_the_request(monkeypatch):
    monkeypatch.setenv("STYLEFORGE_REVISION_FOCUS", "true")
    s, ids = revision()
    s["gate_feedback"] = f"待修订单品集合[{ids[0]},{ids[2]}]：更换鞋子"
    r = runtime(monkeypatch)
    b = r.assemble_bundle("stylist_batch", s)
    assert b.item_aliases and ids[0] not in b.user_message
    assert s["gate_feedback"] in expand_card_references(b)
    assert s["request"] in b.user_message
    explicit = dict(s, request=f"保留 {ids[2]}")
    assert not r.assemble_bundle("stylist_batch", explicit).item_aliases


def test_activity_reserves_are_soft_and_do_not_invent_capabilities():
    from styleforge.agentic.batch_recommendation import _activity_needs, _activity_reserve
    from tests.helpers import make_item

    assert _activity_needs("要举灯牌站很久") == (True, True)
    assert _activity_needs("不用举牌，不必久站") == (False, False)
    bags = [make_item("a", "bag", "clutch"), make_item("b", "bag", "crossbody")]
    assert _activity_reserve(bags, "bag", False, True, False) == ["b"]
    assert not _activity_reserve(bags, "bag", False, False, True)
    tops = [make_item("t", "top", "cropped sweater"), make_item("u", "top", "wool sweater")]
    assert _activity_reserve(tops, "top", True, True, True) == ["u"]
    assert not _activity_reserve(tops, "top", False, True, True)
    shoes = [make_item("x", "shoes", "stiletto heels"), make_item("y", "shoes", "leather sneakers")]
    assert _activity_reserve(shoes, "footwear", False, False, True) == ["y"]


def test_activity_ranking_brings_in_low_relevance_options_without_evicting_pins(monkeypatch):
    from styleforge.agentic.batch_recommendation import BatchRecommendationRunner
    from styleforge.agentic.environment import Environment
    from styleforge.models.agentic_contract import EnvironmentFacts
    from tests.helpers import make_item

    items = [make_item(f"bag{i}", "bag", "clutch") for i in range(20)]
    items += [make_item(f"shoe{i}", "shoes", "ballet flats") for i in range(20)]
    items += [make_item(f"top{i}", "top", "sweater") for i in range(20)]
    items += [make_item("cross", "bag", "crossbody"), make_item("walk", "shoes", "sneakers")]
    env = Environment(None, items, EnvironmentFacts())
    env.request_relevance_scores = {i.item_id: 1.0 for i in items[:-2]}
    monkeypatch.setenv("STYLEFORGE_CONTEXT_ACTIVITY", "true")
    runner = BatchRecommendationRunner(runtime(monkeypatch), env)
    s = {"request": "我需要举牌，久站", "fixed_item_ids": ["bag0"]}
    facts = runner._expanded_candidate_facts(s)
    assert {"bag0", "cross", "walk"} <= {i.item_id for i in facts.request_candidates}
    assert len(facts.request_candidates) <= 32
    assert not runtime(monkeypatch, "off").structured_context.activity
    assert not runtime(monkeypatch, "shadow").structured_context.activity


@pytest.mark.parametrize("failure", ["missing", "invalid_slot", "validation", "missing_preserve"])
def test_revision_keeps_full_cards_on_ambiguous_contract(monkeypatch, failure):
    monkeypatch.setenv("STYLEFORGE_REVISION_FOCUS", "true")
    s, ids = revision()
    rev = s["batch_revision_context"]
    target = rev["targets"][0]
    if failure == "missing":
        target["item_ids"].append("unknown")
    elif failure == "invalid_slot":
        target["replacements"][0]["slot"] = "bag"
    elif failure == "validation":
        rev["phase"] = "validation_repair"
    else:
        target["preserve_item_ids_by_slot"] = {}
    b = runtime(monkeypatch).assemble_bundle("stylist_batch", s)
    assert all(uid in expand_card_references(b) for uid in ids)


def test_final_snapshot_evidence_matches_critic_and_ignores_visual_claims(monkeypatch):
    goal = dict(
        slot="footwear",
        source_text="适合长时间步行",
        goal="鞋履具有可验证的缓震",
        priority="required",
        evidence_basis="product_verification",
        verification_terms=["cushioned", "arch support"],
    )
    shoes = [
        ItemSnapshot(
            item_id=str(UUID(int=i)),
            item_type="shoes",
            description="cushioned insole" if i != 4 else "",
            visual_description="cushioned insole",
        )
        for i in range(1, 5)
    ]
    selected = select_product_evidence_candidates(items=shoes, fit_goals=[goal])
    original = ProductEvidenceRuntimeContext(
        groups=selected.groups,
        pinned_item_ids=selected.item_ids,
        visible_item_ids=selected.item_ids,
    )
    updated = visible_product_evidence(shoes, [goal], original)
    assert len(original.visible_item_ids) == 2
    assert len(updated.visible_item_ids) == 3
    for item in shoes:
        row = build_candidate_evidence_matrix(
            candidate_index=1, items=[item], fit_goals=[goal], requirements=[goal["source_text"]]
        ).rows[0]
        assert (item.item_id in updated.visible_item_ids) == (row.status == "supported")
    assert visible_product_evidence([shoes[-1]], [goal], original).groups[0].status == "unknown"
    assert visible_product_evidence(shoes, [], original) is None
    monkeypatch.setenv("STYLEFORGE_VISIBLE_EVIDENCE", "true")
    s = state()
    s["environment_facts"].request_candidates[:4] = shoes
    s.update(semantic_fit_goals=[goal], batch_context_product_evidence=original)
    r = runtime(monkeypatch)
    b = r.assemble_bundle("stylist_batch", s)
    row = r.structured_context.rows[-1]
    assert row["evidence_added"] == 1 and row["projection_selected"]
    text = expand_card_references(b)
    assert all(f"证据[{i.item_id}]" in text for i in shoes[:3])
    assert f"证据[{shoes[3].item_id}]" not in text
