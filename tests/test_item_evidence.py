from dataclasses import replace

from styleforge.agentic.environment import Environment
from styleforge.agentic.observations import outfit_text
from styleforge.agentic.context.prompt_assembler import _format_batch_candidates
from styleforge.agentic.context.prompt_assembler import _format_extension_fact_body
from styleforge.models.agentic_contract import EnvironmentFacts
from styleforge.orchestration.semantic_constraints import item_satisfies_constraints
from styleforge.services.item_evidence import item_fact_text
from styleforge.tools.extension_items import item_summary

from tests.helpers import make_item


def test_snapshot_observation_and_review_share_provenance_without_function_invention():
    item = replace(
        make_item("shoe", "shoes", "Blue loafers", "blue"),
        features=("ruffles",), color_source="visual_inference", attribute_confidence=0.95,
        feature_sources={"catalog": [], "visual": ["ruffles"],
                         "visual_hints": ["comfortable"]},
    )
    env = Environment(None, [item], EnvironmentFacts())
    outfit = env.snapshot_outfit("o", ["shoe"])
    snapshot = outfit.items[0]
    assert snapshot.features == ["ruffles"]
    assert snapshot.feature_sources == item.feature_sources
    fact = item_fact_text(snapshot)
    assert "catalog_features=-" in fact
    assert "visual_features=ruffles" in fact
    assert "visual_hints(非功能证据)=comfortable" in fact
    assert "formal" not in fact
    assert not item_satisfies_constraints(snapshot, [{
        "slot": "footwear", "source_text": "鞋要舒适", "include_any": ["comfortable"],
        "exclude_any": [],
    }])
    assert fact in outfit_text(outfit)
    assert fact in _format_batch_candidates([{"outfit": outfit}])


def test_legacy_catalog_labels_keep_explicit_source():
    fact = item_fact_text(make_item("shoe", "shoes", "Walking shoes", features=("cushioned",)))
    assert "catalog_features=cushioned" in fact
    assert "visual_features=-" in fact
    assert "comfortable" not in fact


def test_visual_caption_reaches_agents_but_not_functional_gates():
    item = replace(make_item("shoe", "shoes", "Shoes"), description="Source text",
                   visual_description="waterproof and comfortable blue shoes")
    outfit = Environment(None, [item], EnvironmentFacts()).snapshot_outfit("o", ["shoe"])
    assert outfit.items[0].visual_description == item.visual_description
    assert "图像推断，非功能保证" in item_fact_text(outfit.items[0])
    for target in (item, outfit.items[0]):
        assert not item_satisfies_constraints(target, [{"slot": "footwear", "source_text": "防水",
                                                       "include_any": ["waterproof"], "exclude_any": []}])


def test_extension_fact_payload_and_prompt_preserve_visual_caption():
    item = replace(make_item("shoe", "shoes", "Shoes"), visual_description="蓝色闭口鞋")
    summary = item_summary(item)
    assert summary["visual_description"] == item.visual_description
    assert summary["visual_description_source"] == "image_inference_not_functional_proof"
    for facts in ({"anchor_item": summary}, {"wardrobe_matches": [summary]},
                  {"style_wardrobe_items": [summary]}, {"compatible_items_by_slot": {"footwear": [summary]}}):
        prompt = _format_extension_fact_body(facts)
        assert "蓝色闭口鞋" in prompt
        assert "图像推断，非功能保证" in prompt
