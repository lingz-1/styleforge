"""One source-verified public wardrobe shared by all evaluation task types."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from styleforge.core.categories import infer_slot
from styleforge.data.p_outfit import SEMANTIC_TO_ITEM_TYPE, refine_item_type

SCHEMA_VERSION = "styleforge.public-wardrobe.v1"
FIXTURE_NAME = "real_public"
DEFAULT_PATH = Path(__file__).parent / "fixtures/public_wardrobe.json"
CANDIDATE_PATH = Path(__file__).parent / "fixtures/public_wardrobe_candidates.json"
REVIEW_PATH = Path(__file__).parent / "fixtures/public_wardrobe_image_reviews.json"
SLOT_QUOTAS = {"top": 120, "bottom": 100, "one_piece": 80, "footwear": 90,
               "outerwear": 80, "bag": 50, "accessory": 80}
_SUBTYPES = {
    "top": ("sports bra", "t-shirt", "tank", "shirt", "blouse", "sweater", "hoodie"),
    "bottom": ("legging", "jean", "trouser", "short", "skirt", "pant"),
    "one_piece": ("jumpsuit", "maxi", "midi", "mini", "cocktail", "dress"),
    "footwear": ("wellington", "rain boot", "basketball", "training", "running",
                 "sneaker", "loafer", "flat", "oxford", "boot", "sandal", "pump", "heel"),
    "outerwear": ("parka", "puffer", "trench", "blazer", "jacket", "coat", "cape"),
    "bag": ("backpack", "tote", "clutch", "crossbody", "shoulder", "satchel"),
    "accessory": ("scarf", "belt", "necklace", "earring", "bracelet", "ring", "hat"),
}


def source_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_public_manifest(path: Path = DEFAULT_PATH) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION or payload.get("name") != FIXTURE_NAME:
        raise ValueError("Unsupported public wardrobe manifest")
    items = payload.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("Public wardrobe must contain items")
    ids = [str(item.get("dataset_item_id") or "") for item in items]
    keys = [str(item.get("key") or "") for item in items]
    if (any(not value.isdigit() for value in ids) or len(set(ids)) != len(ids)
            or keys != [f"polyvore_raw_{value}" for value in ids]):
        raise ValueError("Public wardrobe item IDs must be unique source IDs")
    if any(item.get("source") != "polyvore" or item.get("features") for item in items):
        raise ValueError("Public wardrobe cannot contain synthetic source labels")
    if set(infer_slot(item["item_type"]) for item in items) != set(SLOT_QUOTAS):
        raise ValueError("Public wardrobe must cover every outfit slot")
    return payload


def visual_role_matches(item: dict[str, Any], attributes: dict[str, Any]) -> bool:
    """Compare wearable roles without confusing a sports bra with underwear."""
    visual_type = attributes.get("item_type", "other")
    return (infer_slot(visual_type) == infer_slot(item["item_type"])
            or (visual_type == "activewear_bra" and item["item_type"] == "top"))


def verified_image_review(item: dict[str, Any], entry: dict[str, Any], review: dict[str, Any]) -> bool:
    """A review binds to the exact image, target, and unchanged model analysis."""
    from styleforge.pipelines.enrich_catalog_vision import target_hash
    from styleforge.services.catalog_attributes import MIN_VISUAL_CONFIDENCE
    return bool(review and review.get("reviewer") == "assistant_direct_image_inspection"
                and review.get("confirmed_source_type") == item["item_type"]
                and review.get("image_sha256") == item["image_sha256"] == entry.get("image_sha256")
                and review.get("target_sha256") == entry.get("target_sha256")
                == target_hash(item["item_type"], item.get("name", ""), item.get("description", ""))
                and review.get("model") == entry.get("model")
                and review.get("prompt_version") == entry.get("prompt_version")
                and review.get("original_attributes") == entry.get("attributes")
                and entry.get("status") == "completed"
                and float(entry.get("attributes", {}).get("confidence") or 0) >= MIN_VISUAL_CONFIDENCE
                and str(review.get("reason") or "").strip())


def validate_visual_coverage(manifest: dict[str, Any], entries: dict[str, Any], *,
                             model: str | None = None, prompt_version: str | None = None) -> None:
    from styleforge.services.catalog_attributes import effective_catalog_facts
    from styleforge.pipelines.enrich_catalog_vision import target_hash
    errors = []
    for item in manifest["items"]:
        entry = entries.get(item["dataset_item_id"], {})
        attributes = entry.get("attributes", {})
        facts = effective_catalog_facts(color=item["color"], features=(), attributes_json=attributes)
        if (entry.get("status") != "completed" or not facts.visual_description
                or not (visual_role_matches(item, attributes) or verified_image_review(
                    item, entry, manifest.get("curation", {}).get("reviewed_classifications", {}).get(item["dataset_item_id"], {})))
                or entry.get("image_sha256") != item["image_sha256"]
                or entry.get("target_sha256") != target_hash(item["item_type"], item.get("name", ""),
                                                             item.get("description", ""))
                or (model is not None and entry.get("model") != model)
                or (prompt_version is not None and entry.get("prompt_version") != prompt_version)):
            errors.append(item["dataset_item_id"])
    if errors:
        raise ValueError(f"Public wardrobe visual facts missing/stale: {len(errors)} items; {errors[:5]}")


def curate_manifest(manifest: dict[str, Any], entries: dict[str, Any], *, model: str,
                    prompt_version: str, required_ids: set[str], min_items: int = 500,
                    image_reviews: dict[str, Any] | None = None) -> dict[str, Any]:
    """Apply one inventory-wide quality policy before any outfit evaluation."""
    import copy
    from styleforge.pipelines.enrich_catalog_vision import target_hash
    from styleforge.services.catalog_attributes import MIN_VISUAL_CONFIDENCE
    accepted = []
    rejected = []
    approved_reviews = {}
    role_projections = []
    for item in manifest["items"]:
        item_id = item["dataset_item_id"]
        entry = entries.get(item_id, {})
        attributes = entry.get("attributes", {})
        # Provider failures are not data-quality exclusions. Complete/retry
        # them first so an API outage cannot shrink the benchmark inventory.
        if (entry.get("status") != "completed" or entry.get("model") != model
                or entry.get("prompt_version") != prompt_version
                or entry.get("image_sha256") != item["image_sha256"]
                or entry.get("target_sha256") != target_hash(item["item_type"], item["name"], item["description"])
                or not str(attributes.get("description") or "").strip()):
            raise ValueError(f"Candidate analysis missing/stale; cannot curate API failures: {item_id}")
        issues = []
        if float(attributes.get("confidence") or 0) < MIN_VISUAL_CONFIDENCE:
            issues.append("target_unreliable_or_not_visible")
        visual_slot = infer_slot(attributes.get("item_type", "other"))
        review = (image_reviews or {}).get(item_id, {})
        approved = verified_image_review(item, entry, review)
        if review and not approved:
            raise ValueError(f"Image review is stale or cannot override unreliable analysis: {item_id}")
        if approved:
            approved_reviews[item_id] = copy.deepcopy(review)
        elif visual_role_matches(item, attributes):
            if visual_slot != infer_slot(item["item_type"]):
                role_projections.append({"id": item_id, "visual_type": attributes["item_type"],
                                         "source_type": item["item_type"], "wearable_role": "top"})
        elif visual_slot not in SLOT_QUOTAS:
            issues.append("unrecognized_or_non_outfit_product")
        elif visual_slot != infer_slot(item["item_type"]):
            issues.append("source_visual_slot_conflict")
        if issues:
            rejected.append({"id": item_id, "issues": issues, "source_type": item["item_type"],
                             "visual_type": attributes.get("item_type"), "confidence": attributes.get("confidence"),
                             "caption": attributes["description"]})
        else:
            accepted.append(item)
    affected = required_ids & {entry["id"] for entry in rejected}
    if affected:
        raise ValueError(f"Required source references need image review; never silently remove anchors: {sorted(affected)}")
    if len(accepted) < min_items or set(infer_slot(item["item_type"]) for item in accepted) != set(SLOT_QUOTAS):
        raise ValueError("Curated common wardrobe is too small or lacks outfit categories")
    result = copy.deepcopy(manifest)
    result["items"] = copy.deepcopy(accepted)
    result["selection"]["candidate_pool_count"] = len(manifest["items"])
    result["selection"]["selected_by_slot"] = dict(Counter(infer_slot(item["item_type"]) for item in accepted))
    result["selection"]["selected_by_type"] = dict(Counter(item["item_type"] for item in accepted))
    result["selection"]["empty_source_descriptions"] = sum(not item["description"] for item in accepted)
    result["curation"] = {"policy_version": "target-grounding-qa.v1", "before": len(manifest["items"]),
                          "after": len(accepted), "excluded": rejected, "model": model,
                          "prompt_version": prompt_version,
                          "reviewed_classifications": approved_reviews,
                          "wearable_role_projections": role_projections,
                          "policy": "Same pre-evaluation image/target/confidence/category rules for all tasks; no outfit scores."}
    return result


def referenced_ids(cases: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    for case in cases.get("cases", []):
        keys = [case.get("anchor_item_key", "")]
        for field in ("current_item_keys", "required_item_keys", "forbidden_item_keys",
                      "required_retrieved_item_keys", "any_retrieved_item_keys"):
            keys.extend(case.get(field, []))
        for key in keys:
            if key:
                if not str(key).startswith("polyvore_raw_"):
                    raise ValueError("Public evaluation references a synthetic item")
                ids.add(str(key).removeprefix("polyvore_raw_"))
    return ids


def select_items(metadata: dict[str, Any], train_ids: set[str], image_root: Path,
                 required: set[str], *, seed: str = "styleforge-public-v1",
                 quotas: dict[str, int] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stratify source garments, never inspect task prompts or model scores."""
    quotas = quotas or SLOT_QUOTAS
    candidates: dict[str, dict[str, Any]] = {}
    groups: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    counts: Counter[str] = Counter()
    for item_id in sorted(train_ids):
        raw = metadata.get(item_id)
        if not isinstance(raw, dict) or raw.get("semantic_category") not in SEMANTIC_TO_ITEM_TYPE:
            continue
        if not item_id.isdigit():
            continue
        text = " ".join(str(raw.get(field) or "") for field in ("title", "description", "url_name"))
        item_type = refine_item_type(raw["semantic_category"], text)
        slot = infer_slot(item_type)
        if slot not in quotas:
            continue
        name = str(raw.get("title") or raw.get("url_name") or "").strip()
        if not name:
            continue
        candidates[item_id] = {
            "key": f"polyvore_raw_{item_id}", "dataset_item_id": item_id,
            "source": "polyvore", "gender": "women", "item_type": item_type,
            "main_category": raw["semantic_category"], "name": name,
            "color": "unknown", "description": str(raw.get("description") or "").strip(),
            "features": [], "image_filename": f"{item_id}.jpg",
            "relative_image_path": f"nondisjoint/train/{item_id}.jpg",
            "image_status": "available", "source_title": str(raw.get("title") or ""),
            "source_url_name": str(raw.get("url_name") or ""),
        }
        subtype = next((token for token in _SUBTYPES[slot] if token in text.casefold()), "other")
        groups[slot][f"{item_type}:{subtype}"].append(item_id)
        counts[slot] += 1
    missing_metadata = required - set(candidates)
    if missing_metadata:
        raise ValueError(f"Required source references unavailable: {sorted(missing_metadata)}")
    for slot_groups in groups.values():
        for values in slot_groups.values():
            values.sort(key=lambda value: hashlib.sha256(f"{seed}:{value}".encode()).hexdigest())
    root = image_root.resolve()
    selected: dict[str, dict[str, Any]] = {}
    rejected_images: list[str] = []

    def accept(item_id: str, *, mandatory: bool = False) -> bool:
        if item_id in selected:
            return False
        item = candidates[item_id]
        path = (root / item["relative_image_path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            rejected_images.append(item_id)
            if mandatory:
                raise ValueError(f"Required source image unavailable: {item_id}")
            return False
        item = {**item, "image_sha256": source_hash(path)}
        selected[item_id] = item
        return True

    for item_id in sorted(required):
        accept(item_id, mandatory=True)
    for slot, quota in quotas.items():
        current = sum(infer_slot(item["item_type"]) == slot for item in selected.values())
        if current > quota:
            raise ValueError(f"Required references exceed the {slot} quota")
        depth = 0
        while current < quota:
            progressed = False
            for group in sorted(groups[slot]):
                values = groups[slot][group]
                if depth < len(values):
                    progressed = True
                    if accept(values[depth]):
                        current += 1
                    if current == quota:
                        break
            if not progressed:
                raise ValueError(f"Not enough source images for {slot}: {current}/{quota}")
            depth += 1
    items = sorted(selected.values(), key=lambda item: (infer_slot(item["item_type"]), item["dataset_item_id"]))
    return items, {"seed": seed, "quotas": quotas, "source_candidates_by_slot": dict(counts),
                   "selected_by_slot": dict(Counter(infer_slot(item["item_type"]) for item in items)),
                   "selected_by_type": dict(Counter(item["item_type"] for item in items)),
                   "required_reference_count": len(required), "missing_image_candidates": rejected_images,
                   "empty_source_descriptions": sum(not item["description"] for item in items),
                   "policy": "Source-category/subtype stratification; no outfit titles, answers or model scores."}


def public_cases(source: dict[str, Any], *, slots: set[str]) -> dict[str, Any]:
    """Version inventory-dependent expectations before any new inference."""
    import copy
    result = copy.deepcopy(source)
    result["schema_version"] = "styleforge.wardrobe-quality-benchmark.v4"
    result["frozen_at"] = "2026-10-03"
    result["public_wardrobe"] = str(DEFAULT_PATH.relative_to(Path(__file__).parents[1]))
    result["notes"] = ["All six tasks share exactly one public wardrobe; no per-task membership filtering.",
                       "V3 requests and references retained except statements assuming a small/sparse wardrobe.",
                       "This is a new development protocol, not a new independent holdout."]
    changes: list[dict[str, Any]] = []
    for case in result["cases"]:
        before = copy.deepcopy(case)
        case["fixture"] = FIXTURE_NAME
        if case["expected_status"] == "infeasible":
            case["expected_status"] = "completed"
            case.pop("required_empty_recommendations", None)
            if case["expected_route"] == "outfit_recommend":
                case["required_slot_alternatives"] = [["top", "bottom", "footwear"], ["one_piece", "footwear"]]
                case["max_results"] = case["min_outfit_count"] = 3
        if case["expected_route"] == "wardrobe_gap":
            case.pop("expected_zero_slots", None)
            case.pop("expected_missing_slots", None)
            case.pop("forbidden_missing_slots", None)
            case["require_exact_slot_counts"] = True
            case["min_gap_count"] = 0
            # Presence of every category does not guarantee every use case is covered.
            if before["fixture"] == "real_sparse":
                case["request"] = "评估公共衣柜的日常通勤覆盖与冗余；区分真实缺口与功能证据未知，不要虚构缺少已有品类，不要给购买链接。"
        if before["fixture"] == "real_sparse" and case["expected_route"] == "outfit_modify":
            case["request"] = "保留当前包和首饰，用现有公共衣柜补齐一套正式通勤装，不虚构单品。"
        if before["fixture"] == "real_sparse" and case["expected_route"] == "wardrobe_compatibility":
            case["request"] = "评估候选白衬衫与公共衣柜的兼容性和重复程度，不要把单件补充说成解决所有场景。"
        if before != case:
            changes.append({"id": case["id"], "previous_fixture": before["fixture"],
                            "changed_fields": {key: {"before": before.get(key), "after": case.get(key)}
                                               for key in before.keys() | case.keys()
                                               if before.get(key) != case.get(key)}})
    result["migration"] = {"source_schema": source["schema_version"], "changes": changes}
    return result
