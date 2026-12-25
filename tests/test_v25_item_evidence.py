"""Item advice must keep verifiable support pieces through candidate selection."""

from dataclasses import replace

import pytest

from styleforge.models.task import TaskExecutionInput
from styleforge.orchestration.task_router import TaskRoute, TaskType
from styleforge.services.wardrobe_retrieval import WardrobeRetrievalOutcome
from styleforge.tools.extension_analysis import _analyze_style_or_item
from tests.helpers import make_item


WARM = dict(
    slot="outerwear", source_text="保暖外套", goal="外套具备保暖性", priority="required",
    evidence_basis="product_verification", capability="warmth", verification_terms=["保暖"],
)


class Knowledge:
    def search(self, *args, **kwargs):
        return [], []


class BiasedRetriever:
    """Rank unsupported blazers first and assign verified items a low score."""

    def __init__(self):
        self.seen = set()

    def search_many(self, queries, groups, *, limit, connection):
        results = []
        for group in groups:
            self.seen.update(item.item_id for item in group)
            ids = [item.item_id for item in group][:limit]
            results.append(WardrobeRetrievalOutcome(
                item_ids=ids, matched=len(ids), mode="semantic", semantic_available=True,
                final_scores={uid: (0.01 if uid == "knit" else 1.0) for uid in ids},
            ))
        return results


def analyze(extra, *, goals=(WARM,), alternative=False, retriever=None):
    choice = [{"slots": ["outerwear", "bag"], "source_text": "保暖外套或包"}]
    route = TaskRoute(
        TaskType.ITEM_ADVICE, "item_advice", 1.0, "llm_semantic_route:item_advice", (),
        {
            "required_slots": ["one_piece", "footwear"] + ([] if alternative else ["outerwear"]),
            "fit_goals": list(goals),
            "slot_choices": choice if alternative else [],
        },
    )
    task = TaskExecutionInput(user_id="u", item_id="anchor", request="这条吊带裙配鞋和保暖外套")
    return _analyze_style_or_item(
        task, route, [
            make_item("anchor", "dress", "墨绿色吊带裙", "green"),
            make_item("shoe", "shoes", "低跟鞋", "beige"),
            *extra,
        ], Knowledge(), wardrobe_retriever=retriever,
    )


def test_hard_product_evidence_precedes_semantic_cutoffs_and_metadata_fallback(monkeypatch):
    retriever = BiasedRetriever()
    blazers = [make_item(f"office-{i}", "outwear", "西装") for i in range(12)]
    knit = make_item("knit", "outwear", "针织开衫", features=("warm",))
    monkeypatch.setattr("styleforge.tools.extension_analysis.group_compatible_items", lambda *a: {})
    output = analyze([*blazers, knit], retriever=retriever)
    assert output.facts["anchor_item"]["item_id"] == "anchor"
    assert "knit" in retriever.seen and not any(uid.startswith("office") for uid in retriever.seen)
    groups = output.facts["compatible_items_by_slot"]
    assert [card["item_id"] for card in groups["outerwear"]] == ["knit"]
    assert "compatibility_warning" in groups["outerwear"][0]
    assert not output.facts["semantic_preflight_issues"]


@pytest.mark.parametrize("override", [
    {"priority": "preferred"}, {"evidence_basis": "visible_assessment"},
])
def test_soft_and_visible_goals_do_not_require_product_proof(override):
    result = analyze([make_item("blazer", "outwear", "西装")], goals=[{**WARM, **override}])
    assert "blazer" in result.candidate_item_ids
    assert not result.facts["semantic_preflight_issues"]


def test_optional_branch_without_verified_item_does_not_cancel_valid_alternative():
    visual = replace(
        make_item("guess", "outwear", "开衫", features=("warm",)),
        feature_sources={"catalog": [], "visual_hints": ["warm"]},
    )
    items = [visual, make_item("bag", "bag", "手拿包")]
    optional = analyze(items, alternative=True)
    assert "bag" in optional.candidate_item_ids and "guess" not in optional.candidate_item_ids
    assert not optional.facts["semantic_preflight_issues"]
    required = analyze(items)
    assert "guess" not in required.candidate_item_ids
    assert required.facts["semantic_preflight_issues"]


def test_same_slot_requires_joint_evidence_even_with_shared_source_text():
    rain = {**WARM, "goal": "防水", "verification_terms": [], "capability": "water_resistance"}
    items = [
        make_item("rain", "outwear", "Rain jacket", features=("waterproof",)),
        make_item("knit", "outwear", "Knit", features=("warm",)),
    ]
    assert analyze(items, goals=[WARM, rain]).facts["semantic_preflight_issues"]
    items.append(make_item("both", "outwear", "Coat", features=("warm", "waterproof")))
    result = analyze(items, goals=[WARM, rain])
    assert [card["item_id"] for card in result.facts["compatible_items_by_slot"]["outerwear"]] == ["both"]


def test_fixed_anchor_cannot_borrow_functional_evidence_from_another_dress():
    goal = {**WARM, "slot": "one_piece", "source_text": "保暖裙装"}
    result = analyze([
        make_item("other", "dress", "Warm dress"),
        make_item("coat", "outwear", "Warm coat"),
    ], goals=[goal])
    assert result.facts["anchor_item"]["item_id"] == "anchor"
    assert any("锚点" in issue for issue in result.facts["semantic_preflight_issues"])


@pytest.mark.parametrize("capability,feature", [
    ("warmth", "warm"),
    ("water_resistance", "waterproof"),
])
def test_visible_capability_recovers_catalog_option_without_evicting_semantic_results(capability, feature):
    goal = {
        **WARM, "evidence_basis": "visible_assessment", "verification_terms": [],
        "capability": capability, "source_text": "外套功能", "goal": "满足指定功能",
    }
    blazers = [make_item(f"office-{i}", "outwear", "西装") for i in range(8)]
    options = [
        make_item("knit", "outwear", "外套", features=(feature,)),
        replace(make_item("visual", "outwear", "外套", features=(feature,)),
                feature_sources={"catalog": [], "visual": [feature]}),
    ]
    result = analyze([*blazers, *options], goals=[goal], retriever=BiasedRetriever())
    cards = result.facts["compatible_items_by_slot"]["outerwear"]
    assert [card["item_id"] for card in cards] == ["knit", *(item.item_id for item in blazers)]
    assert all(card["semantic_score"] == 100 for card in cards[1:])
    assert "semantic_score" not in cards[0]
    assert result.facts["semantic_fit_goals"] == [goal]
    assert not result.facts["semantic_preflight_issues"]


def test_visible_capability_never_restores_a_candidate_excluded_by_another_hard_goal():
    visible = {**WARM, "evidence_basis": "visible_assessment"}
    required = {**WARM, "source_text": "防水", "goal": "防水",
                "verification_terms": [], "capability": "water_resistance"}
    result = analyze([
        make_item("knit", "outwear", "开衫", features=("warm",)),
        make_item("rain", "outwear", "冲锋衣", features=("waterproof",)),
    ], goals=[visible, required], retriever=BiasedRetriever())
    cards = result.facts["compatible_items_by_slot"]["outerwear"]
    assert [card["item_id"] for card in cards] == ["rain"]
    assert not result.facts["semantic_preflight_issues"]
