"""Build a single balanced evaluation wardrobe from the supplied full dataset."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps/api"))

from evals.public_wardrobe import (  # noqa: E402
    DEFAULT_PATH, FIXTURE_NAME, SCHEMA_VERSION, SLOT_QUOTAS, public_cases,
    referenced_ids, select_items, source_hash,
)
from styleforge.common.files import write_json_atomic  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path(r"E:\01-style-dataset\p-outfit"))
    parser.add_argument("--source-cases", type=Path, default=ROOT / "evals/cases/system_quality_v3.json")
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--cases-out", type=Path, default=ROOT / "evals/cases/system_quality_public_v4.json")
    args = parser.parse_args()
    for path in (args.out, args.cases_out):
        if not path.resolve().is_relative_to(ROOT) or path.exists():
            raise ValueError("Outputs must be new files inside the workspace")
    metadata_path = args.dataset_root / "polyvore_item_metadata.json"
    train_path = args.dataset_root / "nondisjoint/train.json"
    source = json.loads(args.source_cases.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    train = json.loads(train_path.read_text(encoding="utf-8"))
    train_ids = {str(item["item_id"]) for outfit in train for item in outfit.get("items", [])}
    image_root = args.dataset_root / "images"
    items, audit = select_items(metadata, train_ids, image_root, referenced_ids(source))
    manifest = {"schema_version": SCHEMA_VERSION, "name": FIXTURE_NAME,
                "user_id": "eval-public-wardrobe", "purpose": "One comprehensive wardrobe for all six tasks",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "image_root": str(image_root.resolve()), "items": items, "selection": audit,
                "source": {"metadata_items": len(metadata), "train_item_ids": len(train_ids),
                           "metadata_sha256": source_hash(metadata_path), "train_sha256": source_hash(train_path),
                           "legacy_cases_sha256": source_hash(args.source_cases)}}
    write_json_atomic(args.out, manifest)
    write_json_atomic(args.cases_out, public_cases(source, slots=set(SLOT_QUOTAS)))
    print(json.dumps({"manifest": str(args.out), "cases": str(args.cases_out),
                      "metadata_items": len(metadata), "train_items": len(train_ids),
                      "selected": len(items), "audit": audit}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
