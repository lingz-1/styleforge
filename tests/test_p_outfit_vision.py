from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.p_outfit_vision import (
    SCHEMA_VERSION,
    catalog_attributes_from_cache_entry,
    load_visual_attribute_cache,
)
from evals.runners.enrich_p_outfit_vision import enrich, load_tasks
from evals.wardrobe_fixtures import load_fixture, seed_fixture
from styleforge.pipelines.enrich_catalog_vision import CatalogVisionTask
from styleforge.repositories.wardrobe_repository import list_items


VISION_ATTRIBUTES = {
    "item_type": "dress",
    "subtype": "midi_dress",
    "primary_color": "purple",
    "colors": ["purple"],
    "pattern": "floral",
    "material": "",
    "formality": "smart-casual",
    "style": ["romantic"],
    "season": ["spring"],
    "fit": "regular",
    "occasion": ["date-night"],
    "cultural_origin": ["none"],
    "silhouette": "A-line",
    "neckline": "round",
    "collar": "none",
    "sleeve_length": "short",
    "length": "midi",
    "brand": "",
    "condition": "good",
    "features": ["ruffles"],
    "description": "紫色印花连衣裙",
    "confidence": 0.93,
}


class FakeVisionClient:
    def __init__(self) -> None:
        self.calls = 0

    def analyze_image(self, image_bytes: bytes, prompt: str) -> dict:
        self.calls += 1
        assert image_bytes == b"p-outfit-image"
        return {
            "type": "midi-dress",
            "subtype": "",
            "primary_color": "purple",
            "colors": ["purple"],
            "pattern": "floral",
            "material": "",
            "formality": "smart-casual",
            "style": ["romantic"],
            "season": ["spring"],
            "fit": "regular",
            "occasion": ["date-night"],
            "cultural_origin": ["none"],
            "silhouette": "A-line",
            "neckline": "round",
            "collar": "none",
            "sleeve_length": "short",
            "length": "midi",
            "brand": "",
            "condition": "good",
            "features": ["ruffles"],
            "description": "紫色印花连衣裙",
            "confidence": 0.93,
        }


def _cache_entry() -> dict:
    return {
        "status": "completed",
        "model": "fake-vision",
        "prompt_version": "prompt-v1",
        "image_sha256": "abc",
        "analyzed_at": "2026-09-21T00:00:00+00:00",
        "attributes": VISION_ATTRIBUTES,
    }


def test_visual_cache_loader_only_returns_completed_entries(tmp_path: Path) -> None:
    path = tmp_path / "vision.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "items": {
                    "ok": _cache_entry(),
                    "failed": {"status": "failed", "attributes": {}},
                },
            }
        ),
        encoding="utf-8",
    )

    loaded = load_visual_attribute_cache(path)
    assert list(loaded) == ["ok"]
    projected = catalog_attributes_from_cache_entry(loaded["ok"])
    assert projected["vision_analysis"]["attributes"]["pattern"] == "floral"


def test_p_outfit_enrichment_is_resumable(tmp_path: Path) -> None:
    image_path = tmp_path / "1.jpg"
    image_path.write_bytes(b"p-outfit-image")
    cache_path = tmp_path / "cache.json"
    task = CatalogVisionTask(
        item_id="1",
        source="p_outfit",
        item_type="dress",
        color="unknown",
        relative_path="nondisjoint/train/1.jpg",
        absolute_path=image_path,
    )
    client = FakeVisionClient()

    first = enrich(
        tasks=[task],
        cache_path=cache_path,
        client=client,
        model="fake-vision",
        progress_every=0,
    )
    second = enrich(
        tasks=[task],
        cache_path=cache_path,
        client=client,
        model="fake-vision",
        progress_every=0,
    )

    assert first["completed"] == 1
    assert second["attempted"] == 0
    assert second["skipped_current"] == 1
    assert second["available_results"] == 1
    assert client.calls == 1


def test_current_benchmark_schema_loads_all_fixture_items(tmp_path: Path) -> None:
    cases_path = tmp_path / "current.json"
    cases_path.write_text(
        json.dumps(
            {
                "schema_version": "styleforge.wardrobe-quality-benchmark.v2",
                "cases": [{"id": "poutfit-0001", "fixture": "p_outfit_all"}],
            }
        ),
        encoding="utf-8",
    )

    tasks = load_tasks(cases_path, tmp_path / "images")

    fixture = load_fixture("p_outfit_all")
    assert len(tasks) == len(fixture.items) == 570
    assert len({task.item_id for task in tasks}) == 570
    assert all(task.relative_path.startswith("nondisjoint/train/") for task in tasks)


@pytest.mark.parametrize("conflict", [False, True])
def test_seed_fixture_projects_visual_attributes_into_runtime_facts(db_conn, conflict) -> None:
    fixture = load_fixture("polyvore_one_piece")
    target = fixture.items[0]
    entry = _cache_entry()
    if not conflict:
        entry["attributes"] = dict(VISION_ATTRIBUTES, primary_color=target.color,
                                   colors=[target.color], description="印花连衣裙")
    seed_fixture(
        db_conn,
        fixture.name,
        visual_attributes={str(target.dataset_item_id): entry},
    )

    seeded = {item.item_id: item for item in list_items(db_conn, fixture.user_id)}
    actual = seeded[target.item_id]
    assert {"floral", "regular", "A-line", "ruffles"}.issubset(actual.features)
    # Image-visible properties may enrich facts, while subjective occasion
    # and style judgements must not become authoritative metadata.
    subjective_only = {"romantic", "date-night"} - set(target.features)
    assert not subjective_only.intersection(actual.features)
    assert actual.item_type == target.item_type
    assert actual.color_conflict is conflict
    assert actual.visual_description == ("" if conflict else "印花连衣裙")
    assert actual.attributes["vision_analysis"]["attributes"]["description"] == entry["attributes"]["description"]
    assert actual.description == target.description
    assert actual.color == target.color
    assert actual.color_source == "catalog"
