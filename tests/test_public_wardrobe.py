from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest

from evals.public_wardrobe import (
    CANDIDATE_PATH, SLOT_QUOTAS, curate_manifest, load_public_manifest, public_cases, select_items, validate_visual_coverage,
)
from evals.quality_benchmark import load_quality_cases
from evals.runners.enrich_public_wardrobe import readiness
from evals.wardrobe_fixtures import load_fixture
from styleforge.core.categories import infer_slot
from styleforge.pipelines.enrich_catalog_vision import target_hash


def test_public_wardrobe_uses_real_images_and_all_slots():
    manifest = load_public_manifest()
    fixture = load_fixture("real_public")
    assert 500 <= len(fixture.items) <= 600
    assert Counter(infer_slot(item.item_type) for item in fixture.items) == manifest["selection"]["selected_by_slot"]
    assert set(infer_slot(item.item_type) for item in fixture.items) == set(SLOT_QUOTAS)
    assert len(set(fixture.item_ids)) == len(fixture.items)
    assert len(load_public_manifest(CANDIDATE_PATH)["items"]) == 600
    assert all(item.source == "polyvore" and not item.features for item in fixture.items)
    assert all((Path(manifest["image_root"]) / item["relative_image_path"]).is_file()
               for item in manifest["items"])


def test_public_cases_share_exactly_one_wardrobe_without_route_answers():
    cases = load_quality_cases(Path("evals/cases/system_quality_public_v4.json"))
    assert len(cases) == 120
    assert {case.fixture for case in cases} == {"real_public"}
    assert len({case.expected_route for case in cases}) == 6
    assert all(not case.requested_task_type for case in cases)
    assert sum(case.split == "validation" for case in cases) == 60
    assert all(case.min_judge_overall == 70 for case in cases if case.expected_status == "completed")


def test_suite_loads_shared_inventory_once_per_read(monkeypatch):
    import evals.quality_benchmark as benchmark
    original = benchmark.load_fixture
    calls = []

    def load(name):
        calls.append(name)
        return original(name)

    monkeypatch.setattr(benchmark, "load_fixture", load)
    path = Path("evals/cases/system_quality_public_v4.json")
    assert len(benchmark.load_quality_cases(path)) == 120
    assert calls == ["real_public"]
    # A subsequent read reloads the manifest rather than serving a stale global cache.
    assert len(benchmark.load_quality_cases(path)) == 120
    assert calls == ["real_public", "real_public"]


def test_inventory_migration_preserves_source_and_removes_false_absence_claims():
    source = json.loads(Path("evals/cases/system_quality_v3.json").read_text(encoding="utf-8"))
    original = deepcopy(source)
    updated = public_cases(source, slots=set(SLOT_QUOTAS))
    assert source == original
    assert len(updated["cases"]) == 120
    assert not any(case["expected_status"] == "infeasible" for case in updated["cases"])
    gaps = [case for case in updated["cases"] if case["expected_route"] == "wardrobe_gap"]
    assert all(not case.get("expected_zero_slots") and not case.get("expected_missing_slots") for case in gaps)
    assert all(case.get("require_exact_slot_counts") and not case.get("forbidden_missing_slots") for case in gaps)
    assert len({case["request"] for case in gaps}) > 5
    assert updated["migration"]["changes"]


def test_source_selection_is_repeatable_and_does_not_require_task_prompts(tmp_path):
    categories = {"tops": "top", "bottoms": "bottom", "all-body": "one_piece",
                  "shoes": "footwear", "outerwear": "outerwear", "bags": "bag", "jewellery": "accessory"}
    metadata = {}
    image_dir = tmp_path / "nondisjoint/train"
    image_dir.mkdir(parents=True)
    for index, category in enumerate(categories):
        for offset in range(3):
            item_id = str(index * 3 + offset + 1)
            metadata[item_id] = {"semantic_category": category, "title": f"Source {item_id}",
                                 "url_name": f"source_{item_id}", "description": ""}
            (image_dir / f"{item_id}.jpg").write_bytes(b"source-image")
    quotas = dict.fromkeys(categories.values(), 2)
    first, audit = select_items(metadata, set(metadata), tmp_path, {"1"}, quotas=quotas)
    second, _ = select_items(metadata, set(metadata), tmp_path, {"1"}, quotas=quotas)
    assert first == second and len(first) == 14
    assert "1" in {item["dataset_item_id"] for item in first}
    assert audit["selected_by_slot"] == quotas
    with pytest.raises(ValueError, match="references unavailable"):
        select_items(metadata, set(metadata), tmp_path, {"999"}, quotas=quotas)


def test_coverage_rejects_missing_caption_stale_image_or_wrong_version():
    item = {"dataset_item_id": "1", "image_sha256": "image", "color": "unknown", "item_type": "shoes"}
    manifest = {"items": [item]}
    entry = {"status": "completed", "image_sha256": "image", "model": "configured",
             "target_sha256": target_hash("shoes", "", ""),
             "prompt_version": "current", "attributes": {"item_type": "shoes", "description": "黑色闭口鞋", "confidence": .95,
                                                            "primary_color": "black"}}
    validate_visual_coverage(manifest, {"1": entry}, model="configured", prompt_version="current")
    for bad in ({}, {"1": {**entry, "image_sha256": "old"}},
                {"1": {**entry, "attributes": {"description": "", "confidence": .95}}},
                {"1": {**entry, "model": "other"}}):
        with pytest.raises(ValueError, match="missing/stale"):
            validate_visual_coverage(manifest, bad, model="configured", prompt_version="current")
    report = readiness(manifest, {"items": {}}, model="configured", prompt_version="current")
    assert not report["ready"] and report["usable"] == 0 and report["caption_coverage"] == 0


def test_curation_is_global_and_cannot_exclude_api_failures_or_required_anchors():
    manifest = load_public_manifest(CANDIDATE_PATH)
    original = deepcopy(manifest)
    entries = {item["dataset_item_id"]: {"status": "completed", "model": "configured", "prompt_version": "current",
               "image_sha256": item["image_sha256"],
               "target_sha256": target_hash(item["item_type"], item["name"], item["description"]),
               "attributes": {"description": "可见衣物", "item_type": item["item_type"], "confidence": .95}}
               for item in manifest["items"]}
    first = manifest["items"][0]["dataset_item_id"]
    entries[first]["attributes"] = {"description": "非衣物文字页", "item_type": "other", "confidence": 0}
    curated = curate_manifest(manifest, entries, model="configured", prompt_version="current", required_ids=set())
    assert len(curated["items"]) == 599
    assert curated["curation"]["excluded"][0]["id"] == first
    assert manifest == original
    with pytest.raises(ValueError, match="never silently remove anchors"):
        curate_manifest(manifest, entries, model="configured", prompt_version="current", required_ids={first})
    entries[first]["status"] = "failed"
    with pytest.raises(ValueError, match="cannot curate API failures"):
        curate_manifest(manifest, entries, model="configured", prompt_version="current", required_ids=set())


def test_seeded_test_users_share_same_enriched_inventory_not_task_specific_members(db_conn):
    from evals.wardrobe_fixtures import seed_fixture
    from styleforge.repositories.wardrobe_repository import list_items
    manifest = load_public_manifest()
    entries = {item["dataset_item_id"]: {"status": "completed", "model": "fake-unit-test",
               "prompt_version": "unit-test", "image_sha256": item["image_sha256"],
               "target_sha256": target_hash(item["item_type"], item["name"], item["description"]),
               "attributes": {"description": f"可见单品 {item['dataset_item_id']}",
                              "item_type": item["item_type"], "confidence": .95, "primary_color": "blue"}}
               for item in manifest["items"]}
    with pytest.raises(ValueError, match="missing/stale"):
        seed_fixture(db_conn, "real_public", user_id="partial", visual_attributes={})
    assert not list_items(db_conn, "partial")
    one = seed_fixture(db_conn, "real_public", user_id="task-user-one", visual_attributes=entries)
    two = seed_fixture(db_conn, "real_public", user_id="task-user-two", visual_attributes=entries)
    first = list_items(db_conn, one.user_id)
    second = list_items(db_conn, two.user_id)
    assert {item.item_id for item in first} == {item.item_id for item in second} == set(one.item_ids)
    assert len(first) == len(manifest["items"])
    assert all(item.visual_description and item.color == "blue" for item in first + second)
    raw = {item["dataset_item_id"]: item["description"] for item in manifest["items"]}
    assert all(item.description == raw[item.dataset_item_id] for item in first + second)


def test_image_review_is_hash_bound_preserves_original_and_never_overrides_low_confidence():
    from evals.public_wardrobe import verified_image_review
    item = {"dataset_item_id": "1", "item_type": "outwear", "color": "unknown", "image_sha256": "image"}
    entry = {"status": "completed", "model": "configured", "prompt_version": "current",
             "image_sha256": "image", "target_sha256": target_hash("outwear", "", ""),
             "attributes": {"item_type": "other", "description": "灰色几何斗篷", "confidence": .98}}
    review = {"reviewer": "assistant_direct_image_inspection", "confirmed_source_type": "outwear",
              "image_sha256": "image", "target_sha256": entry["target_sha256"], "model": "configured",
              "prompt_version": "current", "original_attributes": deepcopy(entry["attributes"]),
              "reason": "Image confirms a shoulder/body covering outer layer."}
    manifest = {"items": [item], "curation": {"reviewed_classifications": {"1": review}}}
    validate_visual_coverage(manifest, {"1": entry}, model="configured", prompt_version="current")
    assert readiness(manifest, {"items": {"1": entry}}, model="configured", prompt_version="current")["ready"]
    for bad in ({**review, "image_sha256": "old"}, {**review, "original_attributes": {}},
                {**review, "model": "wrong"}, {**review, "reason": ""}):
        assert not verified_image_review(item, entry, bad)
    low = deepcopy(entry)
    low["attributes"]["confidence"] = .3
    assert not verified_image_review(item, low, {**review, "original_attributes": low["attributes"]})
    assert entry["attributes"]["item_type"] == "other"


def test_sports_bra_source_top_is_wearable_role_not_underwear_or_other_roles():
    from evals.public_wardrobe import visual_role_matches
    assert visual_role_matches({"item_type": "top"}, {"item_type": "activewear_bra"})
    assert not visual_role_matches({"item_type": "top"}, {"item_type": "underwear"})
    assert not visual_role_matches({"item_type": "dress"}, {"item_type": "activewear_bra"})


def test_source_refinement_does_not_find_suit_inside_swimsuit():
    from styleforge.data.p_outfit import refine_item_type
    assert refine_item_type("all-body", "black swimsuit") == "dress"
    assert refine_item_type("all-body", "blue jumpsuit") == "jumpsuit"
    assert refine_item_type("all-body", "tailored suit") == "suit"
