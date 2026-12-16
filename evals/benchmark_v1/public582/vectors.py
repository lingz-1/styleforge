"""Expose only the frozen fixture's image vectors to the pilot retriever."""
from contextlib import closing
from pathlib import Path
import sqlite3

from styleforge.services.catalog_vector_store import CatalogVectorStore

CACHE = Path(__file__).resolve().parents[3]/'artifacts/evaluation/public/public_wardrobe_fashionclip.sqlite3'


class PublicVectorStore(CatalogVectorStore):
    def __init__(self, ids, vectors):
        self.item_ids = ids
        self.position_by_id = {key: n for n, key in enumerate(ids)}
        self.embeddings = vectors
        self.manifest = {"status": "completed", "source": "public-fashionclip-512"}


def public_vector_store(items, path=CACHE):
    import numpy as np

    bound = {str(item.dataset_item_id): item.item_id for item in items}
    if len(bound) != len(items) or len(set(bound.values())) != len(items):
        raise ValueError("Ambiguous public wardrobe identity")
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as cache:
        rows = {key: blob for key,blob in cache.execute(
            "SELECT dataset_item_id, vector FROM item_embeddings WHERE modality='image' AND dimension=512"
        ) if key in bound}
    if rows.keys() != bound.keys():
        raise ValueError(f"Missing public image vectors: {len(bound.keys()-rows.keys())}")
    vectors = []
    for key in bound:
        vector = np.frombuffer(rows[key],dtype='<f4')
        if vector.size != 512 or not np.isfinite(vector).all() or np.linalg.norm(vector)<1e-8:
            raise ValueError(f"Invalid image vector for {key}")
        vectors.append(vector / np.linalg.norm(vector))
    return PublicVectorStore(list(bound.values()),np.stack(vectors))
