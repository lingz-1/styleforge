"""Analyze every shared-wardrobe image with the configured multimodal API."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps/api"))

from evals.public_wardrobe import (  # noqa: E402
    DEFAULT_PATH, load_public_manifest, source_hash, verified_image_review, visual_role_matches,
)
from evals.runners.enrich_p_outfit_vision import enrich  # noqa: E402
from styleforge.common.console import configure_utf8_console  # noqa: E402
from styleforge.common.files import write_json_atomic  # noqa: E402
from styleforge.core.categories import infer_slot  # noqa: E402
from styleforge.core.config import Settings  # noqa: E402
from styleforge.pipelines.enrich_catalog_vision import CatalogVisionTask, _prompt_version, target_hash  # noqa: E402
from styleforge.services.catalog_attributes import effective_catalog_facts  # noqa: E402
from styleforge.vision.clothing_analysis import build_analysis_prompt  # noqa: E402
from styleforge.vision.vision_client import vision_client_from_settings  # noqa: E402

DEFAULT_CACHE = ROOT / "artifacts/evaluation/public/public_wardrobe_vision.json"
DEFAULT_AUDIT = ROOT / "artifacts/evaluation/public/public_wardrobe_readiness.json"


def load_tasks(manifest: dict) -> list[CatalogVisionTask]:
    root = Path(manifest["image_root"]).resolve()
    tasks = []
    for item in manifest["items"]:
        path = (root / item["relative_image_path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file() or source_hash(path) != item["image_sha256"]:
            raise ValueError(f"Source image missing/changed: {item['dataset_item_id']}")
        tasks.append(CatalogVisionTask(item_id=item["dataset_item_id"], source="p_outfit",
                                     item_type=item["item_type"], color=item["color"],
                                     source_name=item["name"], source_description=item["description"],
                                     relative_path=item["relative_image_path"], absolute_path=path))
    return tasks


def readiness(manifest: dict, cache: dict, *, model: str, prompt_version: str) -> dict:
    issues = []
    by_slot: Counter[str] = Counter()
    captions = 0
    mismatches = []
    for item in manifest["items"]:
        item_id = item["dataset_item_id"]
        entry = cache.get("items", {}).get(item_id, {})
        attributes = entry.get("attributes", {})
        problems = []
        if entry.get("status") != "completed":
            problems.append("analysis_missing_or_failed")
        if entry.get("image_sha256") != item["image_sha256"]:
            problems.append("image_version_mismatch")
        if entry.get("model") != model or entry.get("prompt_version") != prompt_version:
            problems.append("analysis_version_mismatch")
        if entry.get("target_sha256") != target_hash(item["item_type"], item.get("name", ""),
                                                     item.get("description", "")):
            problems.append("target_metadata_version_mismatch")
        facts = effective_catalog_facts(color=item["color"], features=(), attributes_json=attributes)
        if not facts.visual_description:
            problems.append("caption_empty_or_low_confidence")
        else:
            captions += 1
        if problems:
            issues.append({"id": item_id, "issues": problems, "error_code": entry.get("error_code", "")})
        else:
            by_slot[infer_slot(item["item_type"])] += 1
        if (entry.get("status") == "completed"
                and not (visual_role_matches(item, attributes) or verified_image_review(
                    item, entry, manifest.get("curation", {}).get("reviewed_classifications", {}).get(item_id, {})))):
            if not problems:
                issues.append({"id": item_id, "issues": ["source_visual_slot_conflict"], "error_code": ""})
                by_slot[infer_slot(item["item_type"])] -= 1
            mismatches.append({"id": item_id, "catalog_type": item["item_type"], "visual_type": attributes.get("item_type", "other")})
    return {"schema_version": "styleforge.public-wardrobe-readiness.v1", "ready": not issues,
            "selected": len(manifest["items"]), "usable": len(manifest["items"]) - len(issues),
            "caption_coverage": captions, "usable_by_slot": dict(by_slot), "issues": issues,
            "reviewed_classification_count": len(manifest.get("curation", {}).get("reviewed_classifications", {})),
            "wearable_role_projection_count": len(manifest.get("curation", {}).get("wearable_role_projections", [])),
            "type_disagreements_for_review": mismatches, "model": model, "prompt_version": prompt_version}


def main() -> None:
    configure_utf8_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wardrobe", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--min-interval", type=float, default=2.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for path in (args.cache, args.audit):
        if not path.resolve().is_relative_to(ROOT):
            raise ValueError("Visual outputs must stay inside the workspace")
    settings = Settings.from_env()
    manifest = load_public_manifest(args.wardrobe)
    tasks = load_tasks(manifest)
    print(json.dumps({"selected": len(tasks), "model": settings.vision_model,
                      "configured": settings.vision_enabled, "workers": args.workers,
                      "image_hashes_verified": True}, ensure_ascii=False), flush=True)
    if args.dry_run:
        return
    client = vision_client_from_settings(settings)
    if client is None:
        raise ValueError("Configured multimodal API is disabled")
    client.min_request_interval = max(0.0, args.min_interval)
    try:
        summary = enrich(tasks=tasks, cache_path=args.cache, client=client, model=settings.vision_model,
                         workers=args.workers, progress_every=5, force=args.force, max_provider_failures=5)
    except RuntimeError as error:
        summary = {"aborted": True, "reason": str(error)}
    audit = readiness(manifest, json.loads(args.cache.read_text(encoding="utf-8")),
                      model=settings.vision_model, prompt_version=_prompt_version(build_analysis_prompt()))
    audit["manifest_sha256"] = source_hash(args.wardrobe)
    audit["cache_sha256"] = source_hash(args.cache)
    write_json_atomic(args.audit, audit)
    print(json.dumps({"summary": summary, "ready": audit["ready"], "usable": audit["usable"],
                      "caption_coverage": audit["caption_coverage"],
                      "type_disagreement_count": len(audit["type_disagreements_for_review"])},
                     ensure_ascii=False, indent=2), flush=True)
    if not audit["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
