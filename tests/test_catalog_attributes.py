from __future__ import annotations

import json

from styleforge.services.catalog_attributes import effective_catalog_facts
from styleforge.pipelines.enrich_catalog_vision import _catalog_color_labels


def test_visual_attributes_fill_unknown_color_and_enrich_visible_features() -> None:
    payload = {
        "vision_analysis": {
            "attributes": {
                "primary_color": "navy",
                "pattern": "striped",
                "fit": "tailored",
                "style": ["classic"],
                "occasion": ["work"],
                "features": ["pleats"],
                "confidence": 0.91,
            }
        }
    }
    facts = effective_catalog_facts(
        color="unknown",
        features=("wool",),
        attributes_json=json.dumps(payload),
    )

    assert facts.color == "navy"
    assert facts.color_source == "visual_inference"
    assert facts.confidence == 0.91
    assert facts.features == (
        "wool",
        "striped",
        "tailored",
        "pleats",
    )


def test_visual_semantic_judgements_do_not_become_catalog_features() -> None:
    payload = {
        "vision_analysis": {
            "attributes": {
                "pattern": "checkered",
                "formality": "casual",
                "style": ["party", "romantic"],
                "occasion": ["date-night", "travel"],
                "season": ["summer"],
                "confidence": 0.95,
            }
        }
    }

    facts = effective_catalog_facts(
        color="black",
        features=("formal",),
        attributes_json=payload,
    )

    assert facts.features == ("formal", "checkered")


def test_visual_free_text_function_claims_are_hints_not_feature_facts() -> None:
    facts = effective_catalog_facts(
        color="unknown", features=("catalog-label",),
        attributes_json={"primary_color": "blue", "pattern": "floral",
                         "features": ["waterproof", "comfortable", "formal", "ruffles"],
                         "confidence": 0.95},
    )
    assert facts.features == ("catalog-label", "floral", "ruffles")
    assert facts.feature_sources == {
        "catalog": ["catalog-label"], "visual": ["floral", "ruffles"],
        "visual_hints": ["waterproof", "comfortable", "formal"],
    }


def test_visual_attributes_never_replace_known_color_or_use_low_confidence() -> None:
    payload = {
        "vision_analysis": {
            "attributes": {
                "primary_color": "red",
                "pattern": "floral",
                "confidence": 0.4,
            }
        }
    }
    facts = effective_catalog_facts(
        color="black",
        features=("minimal",),
        attributes_json=payload,
    )

    assert facts.color == "black"
    assert facts.color_source == "catalog"
    assert facts.features == ("minimal",)


def test_invalid_attributes_json_degrades_to_catalog_facts() -> None:
    facts = effective_catalog_facts(
        color="beige", features=("soft",), attributes_json="{not-json"
    )
    assert facts.color == "beige"
    assert facts.features == ("soft",)
    assert facts.attributes == {}


def test_visual_caption_is_separate_and_requires_confidence():
    payload = {"primary_color": "blue", "description": "蓝色防水运动鞋", "confidence": .95}
    facts = effective_catalog_facts(color="unknown", features=(), attributes_json=payload)
    assert facts.visual_description == "蓝色防水运动鞋"
    assert "waterproof" not in facts.features
    assert not effective_catalog_facts(color="unknown", features=(),
                                       attributes_json={**payload, "confidence": .2}).visual_description


def test_multicolor_catalog_labels_are_normalized_for_evaluation() -> None:
    assert _catalog_color_labels("Black Gold") == {"black", "gold"}
    assert _catalog_color_labels("Light blue, Mint green") == {"light-blue", "blue", "green"}
    assert _catalog_color_labels("Blush Rose") == {"pink"}


def test_visual_conflict_suppresses_caption_but_retains_structured_facts():
    attributes = {"primary_color": "tan", "colors": ["tan", "brown", "beige"],
                  "description": "米色宽檐草帽", "pattern": "geometric", "confidence": .9}
    facts = effective_catalog_facts(color="black", features=(), attributes_json=attributes)
    assert facts.color_conflict and not facts.visual_description
    assert facts.color == "black" and facts.feature_sources["visual"] == ["geometric"]
    assert facts.attributes["description"] == "米色宽檐草帽"
    for color in ("unknown", "Beige", "black/brown", "khaki"):
        facts = effective_catalog_facts(color=color, features=(), attributes_json=attributes)
        assert not facts.color_conflict and facts.visual_description == "米色宽檐草帽"
