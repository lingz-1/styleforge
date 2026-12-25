"""Exact matches require independent catalog evidence for every facet."""

import json

import pytest

from styleforge.orchestration.item_lookup import Facet, Lookup
from styleforge.repositories.lookup_profile import PROFILE_VERSION, read_profile
from styleforge.services.item_lookup import grouped_lookup
from styleforge.services.lookup_attributes import assess, fuse
from tests.helpers import make_item


def facet(field, value, exclude=False):
    return Facet(field=field, value=value, source=value, exclude=exclude)


def test_explicit_product_specs_fill_missing_fields_and_keep_provenance():
    query = Lookup(
        category="top", facets=[facet("color", "blue"), facet("sleeve_length", "long sleeve")]
    )
    items = [
        make_item("spec", "top", "Shirt", description="Colour: royal-blue. Long sleeves."),
        make_item("caption", "top", "Shirt", description="Long sleeves. Pair with a blue skirt."),
        make_item("contrast", "top", "Shirt", description="Long sleeves. Blue trim."),
    ]
    exact, similar, _ = grouped_lookup(query, items, None, None)
    assert [x["item_id"] for x in exact] == ["spec"]
    assert {e["source"] for e in exact[0]["conditions"]} == {"catalog.description"}
    assert {x["item_id"] for x in similar} == {"caption", "contrast"}


@pytest.mark.parametrize(
    "description,field,value",
    [
        ("Wear with black pants.", "color", "black"),
        ("Goes best with leather sneakers.", "material", "leather"),
        ("Pair it with a long sleeve blouse.", "sleeve_length", "long sleeve"),
        ("Color: blue and white", "color", "blue"),
        ("Black/animal print.", "color", "black"),
        ("No black shirts included.", "color", "black"),
        ("Black leather sole.", "material", "leather"),
        ("Faux leather upper.", "material", "leather"),
        ("Leather lining.", "material", "leather"),
        ("Wool sweater with metal buttons. 100% cotton.", "material", "cotton"),
        ("Wool blend.", "material", "wool"),
    ],
)
def test_ambiguous_or_unrelated_descriptions_cannot_create_exact_hits(description, field, value):
    profile = fuse("Article", "", {}, description=description)
    assert assess(profile, facet(field, value)) != "matched"


def test_unanswerable_request_never_promotes_partial_matches():
    spec = Lookup(category="shoes", facets=[facet("color", "red"), facet("material", "suede")])
    items = [
        make_item("a", "shoes", "Suede boots", description="Color: blue."),
        make_item("b", "shoes", "Red shoes", description="Suede lining."),
    ]
    exact, similar, info = grouped_lookup(spec, items, None, None)
    assert exact == []
    assert info["reason"] == "similar_only"
    assert {card["item_id"] for card in similar} == {"a", "b"}


def test_conflicting_evidence_and_reused_vision_caption_stay_uncertain():
    conflict = fuse("White shirt", "", {}, description="Pair with blue jeans. Color: black.")
    assert conflict["color"]["status"] == "conflict"
    assert assess(conflict, facet("color", "white", True)) == "unknown"
    caption = "White blouse. Short sleeves."
    profile = fuse(
        "Blouse", "", {"vision_analysis": {"attributes": {
            "primary_color": "white", "confidence": 0.4, "description": caption,
        }}}, description=caption,
    )
    assert profile["color"]["status"] == "tentative"
    assert "sleeve_length" not in profile


def test_specific_types_and_colors_preserve_subtype_distinctions():
    coat = fuse("Parka", "", {}, description="Colour: dark blue.")
    assert assess(coat, facet("color", "navy")) == "matched"
    assert assess(coat, facet("color", "blue")) == "different"
    assert assess(coat, facet("subtype", "coat")) == "matched"
    assert assess(fuse("Coat", "", {}), facet("subtype", "parka")) != "matched"


def test_material_blends_and_field_aliases_are_not_pure_fiber_claims():
    profile = fuse("Wool-blend coat", "", {"sleeve_length": "long"})
    assert assess(profile, facet("material", "wool blend")) == "matched"
    assert assess(profile, facet("material", "wool", True)) == "unknown"
    assert assess(profile, facet("sleeve_length", "long sleeved")) == "matched"
    assert "material" not in fuse("Faux leather jacket", "", {})


def test_old_profiles_recompute_from_raw_catalog_without_needing_a_migration():
    row = {
        "name": "Shirt", "description": "Long sleeves.", "color": "unknown",
        "attributes_json": "{}", "features_json": "[]",
        "lookup_profile_json": json.dumps({"version": 1, "fields": {}}),
    }
    profile = read_profile(row)
    assert profile["sleeve_length"]["values"] == ["long sleeve"]
    row["lookup_profile_json"] = json.dumps({"version": PROFILE_VERSION, "fields": profile})
    assert read_profile(row) == profile
