"""Compare the configured catalog, embedding rows and FAISS index without writes."""

import json
from collections import Counter

import faiss
import numpy as np

from styleforge.core.config import Settings
from styleforge.repositories.database import connect


def main() -> None:
    settings = Settings.from_env()
    emb, idx = settings.embedding_dir, settings.index_dir
    ids, indexed = [
        json.loads((folder / "item_ids.json").read_text(encoding="utf8"))
        for folder in (emb, idx)
    ]
    vectors = np.load(emb / "embeddings.npy", mmap_mode="r")
    index = faiss.read_index(str(idx / "fashionclip.index"))
    with connect(settings.database_dsn) as db:
        db.execute("SET TRANSACTION READ ONLY")
        catalog = {
            str(row["item_id"]): (
                "personal" if row["source"].startswith("personal-") else "other",
                row["embedding_status"],
            )
            for row in db.execute("SELECT item_id, source, embedding_status FROM catalog_items")
        }
        personal = {
            str(row["item_id"]) for row in db.execute("SELECT item_id FROM personal_item_embeddings")
        }
        demo = {
            str(row["item_id"]) for row in db.execute(
                "SELECT item_id FROM wardrobe_items WHERE user_id = 'demo-user' AND active = 1"
            )
        }
    keys = set(map(str, ids))
    print(f"catalog={len(catalog)} embeddings={vectors.shape} faiss={(index.ntotal, index.d)}")
    outside = catalog.keys() - keys
    print(f"missing_in_catalog={len(keys - catalog.keys())} outside_index={len(outside)}")
    print(f"demo_active={len(demo)} demo_indexed={len(demo & keys)} "
          f"demo_personal_outside={len((demo - keys) & personal)}")
    print(f"outside_with_personal_embeddings={len(personal & outside)}")
    print("outside_by_source_status", Counter(catalog[key] for key in outside))
    if ids != indexed or len(keys) != len(ids) or keys - catalog.keys():
        raise SystemExit("Item IDs inconsistent")
    if vectors.shape != (index.ntotal, index.d) or len(ids) != index.ntotal:
        raise SystemExit("Index dimensions inconsistent")
    for folder in (emb, idx):
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
        if (manifest["total_items"], manifest["dimension"]) != vectors.shape:
            raise SystemExit("Manifest inconsistent")


if __name__ == "__main__":
    main()
