"""Publish one source-grounded common wardrobe after all candidate API calls."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps/api"))

from evals.p_outfit_vision import load_visual_attribute_cache  # noqa: E402
from evals.public_wardrobe import (  # noqa: E402
    CANDIDATE_PATH, DEFAULT_PATH, REVIEW_PATH, curate_manifest, load_public_manifest, referenced_ids, source_hash,
)
from evals.runners.enrich_public_wardrobe import DEFAULT_AUDIT, DEFAULT_CACHE, readiness  # noqa: E402
from styleforge.common.files import write_json_atomic  # noqa: E402
from styleforge.core.config import Settings  # noqa: E402
from styleforge.pipelines.enrich_catalog_vision import _prompt_version  # noqa: E402
from styleforge.vision.clothing_analysis import build_analysis_prompt  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=CANDIDATE_PATH)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--image-reviews", type=Path, default=REVIEW_PATH)
    args = parser.parse_args()
    if (not args.out.resolve().is_relative_to(ROOT) or not args.audit.resolve().is_relative_to(ROOT)
            or args.source.resolve() == args.out.resolve()):
        raise ValueError("Publish inside workspace, preserving the candidate manifest")
    if args.out.exists():
        previous = load_public_manifest(args.out)
        parent_hash = previous.get("curation", {}).get("candidate_manifest_sha256")
        if source_hash(args.out) != source_hash(args.source) and parent_hash != source_hash(args.source):
            raise ValueError("Refuse to overwrite an unrelated public manifest")
    source = load_public_manifest(args.source)
    cases = json.loads((ROOT / "evals/cases/system_quality_public_v4.json").read_text(encoding="utf-8"))
    settings = Settings.from_env()
    reviews = json.loads(args.image_reviews.read_text(encoding="utf-8")) if args.image_reviews.exists() else {}
    if reviews and reviews.get("schema_version") != "styleforge.public-wardrobe-image-reviews.v1":
        raise ValueError("Unsupported image review schema")
    curated = curate_manifest(source, load_visual_attribute_cache(args.cache), model=settings.vision_model,
                              prompt_version=_prompt_version(build_analysis_prompt()), required_ids=referenced_ids(cases),
                              image_reviews=reviews.get("items", {}))
    curated["curation"]["candidate_manifest_sha256"] = source_hash(args.source)
    curated["curation"]["vision_cache_sha256"] = source_hash(args.cache)
    write_json_atomic(args.out, curated)
    cache = json.loads(args.cache.read_text(encoding="utf-8"))
    audit = readiness(curated, cache, model=settings.vision_model, prompt_version=_prompt_version(build_analysis_prompt()))
    audit.update({"candidate_count": len(source["items"]), "excluded_candidate_count": len(curated["curation"]["excluded"]),
                  "manifest_sha256": source_hash(args.out), "cache_sha256": source_hash(args.cache)})
    write_json_atomic(args.audit, audit)
    print(json.dumps({"selected": len(curated["items"]), "excluded": len(curated["curation"]["excluded"]),
                      "by_slot": curated["selection"]["selected_by_slot"]}, indent=2))


if __name__ == "__main__":
    main()
