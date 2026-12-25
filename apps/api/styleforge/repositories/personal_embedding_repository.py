"""PostgreSQL-backed FashionCLIP embeddings for personal wardrobe items."""

from __future__ import annotations

from styleforge.repositories.database import Connection
from datetime import datetime, timezone
from typing import Mapping, Sequence


def upsert_personal_embedding(
    connection: Connection,
    *,
    item_id: str,
    vector,
    embedding_kind: str,
    model_revision: str,
    input_fingerprint: str = "",
    expected_revision: int | None = None,
) -> bool:
    import numpy as np

    normalized = np.asarray(vector, dtype=np.float32).reshape(-1)
    if normalized.size == 0 or not np.all(np.isfinite(normalized)):
        raise ValueError("Personal embedding must be a finite non-empty vector")
    norm = float(np.linalg.norm(normalized))
    if norm <= 1e-12:
        raise ValueError("Personal embedding must be non-zero")
    normalized = np.ascontiguousarray(normalized / norm, dtype=np.float32)
    # Lock the catalog row first, just as invalidation does. Never publish a
    # vector after its source photo or the text fallback has been replaced.
    if expected_revision is not None:
        current = connection.execute(
            "SELECT 1 FROM catalog_items WHERE item_id = %s AND image_revision = %s FOR UPDATE",
            (item_id, expected_revision),
        ).fetchone()
        if current is None:
            return False
    connection.execute(
        """
        INSERT INTO personal_item_embeddings(
            item_id, embedding_kind, dimension, vector_blob, model_revision,
            input_fingerprint, embedded_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT(item_id) DO UPDATE SET
            embedding_kind = excluded.embedding_kind,
            dimension = excluded.dimension,
            vector_blob = excluded.vector_blob,
            model_revision = excluded.model_revision,
            input_fingerprint = excluded.input_fingerprint,
            embedded_at = excluded.embedded_at
        """,
        (
            item_id,
            embedding_kind,
            int(normalized.size),
            normalized.tobytes(),
            model_revision,
            input_fingerprint,
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    connection.execute(
        "UPDATE catalog_items SET embedding_status = 'ready' WHERE item_id = %s",
        (item_id,),
    )
    return True


def mark_personal_embedding_failed(
    connection: Connection,
    item_ids: Sequence[str],
    *,
    expected_revisions: Mapping[str, int],
) -> None:
    connection.executemany(
        "UPDATE catalog_items SET embedding_status = 'failed' "
        "WHERE item_id = %s AND image_revision = %s AND embedding_status <> 'ready'",
        ((item_id, expected_revisions[item_id]) for item_id in sorted(item_ids)),
    )


def invalidate_personal_embeddings(
    connection: Connection,
    item_ids: Sequence[str],
) -> None:
    """Atomically hide and remove vectors whose source input has changed."""
    ids = tuple(dict.fromkeys(str(item_id) for item_id in item_ids if item_id))
    if not ids:
        return
    connection.execute(
        "UPDATE catalog_items SET embedding_status = 'pending', image_revision = image_revision + 1 "
        "WHERE item_id = ANY(%s)",
        (list(ids),),
    )
    connection.execute(
        "DELETE FROM personal_item_embeddings WHERE item_id = ANY(%s)",
        (list(ids),),
    )


def list_retryable_personal_item_ids(
    connection: Connection,
    *,
    user_id: str,
    requested_item_ids: Sequence[str] = (),
    limit: int = 200,
) -> list[str]:
    """Return this user's confirmed pending/failed items, never another user's."""
    cap = max(1, min(int(limit), 200))
    item_ids = tuple(dict.fromkeys(str(item_id) for item_id in requested_item_ids if item_id))
    params: list[object] = [user_id]
    requested_filter = ""
    if item_ids:
        requested_filter = "AND p.item_id = ANY(%s)"
        params.append(list(item_ids))
    params.append(cap)
    rows = connection.execute(
        f"""
        SELECT p.item_id
        FROM personal_wardrobe_items AS p
        JOIN catalog_items AS c ON c.item_id = p.item_id
        WHERE p.user_id = %s
          AND p.ownership_status = 'owned'
          AND p.review_status = 'confirmed'
          AND c.embedding_status IN ('pending', 'failed')
          {requested_filter}
        ORDER BY p.updated_at, p.item_id
        LIMIT %s
        """,  # noqa: S608 - only the fixed optional clause is interpolated
        params,
    ).fetchall()
    return [str(row["item_id"]) for row in rows]


class PersonalEmbeddingStore:
    """Score normalized personal vectors without rebuilding the global matrix."""

    def __init__(self, connection: Connection) -> None:
        self.connection = connection

    def score_items(self, query_vector, allowed_item_ids: Sequence[str]) -> dict[str, float]:
        import numpy as np

        item_ids = tuple(dict.fromkeys(allowed_item_ids))
        if not item_ids:
            return {}
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(query))
        if norm <= 1e-12:
            raise ValueError("Query vector must be non-zero")
        query = query / norm
        keys, matrix = self._matrix(item_ids, query.size)
        if not keys:
            return {}
        scores = np.einsum("ij,j->i", matrix, query)
        return dict(zip(keys, scores.tolist(), strict=True))

    def _matrix(self, item_ids, dimension, kinds=()):
        """Fetch only eligible vectors in binary form for this request."""
        import numpy as np

        rows = self.connection.execute(
            """SELECT p.item_id, p.vector_blob FROM personal_item_embeddings p
               JOIN catalog_items c ON c.item_id = p.item_id
               WHERE p.item_id = ANY(%s::text[]) AND c.embedding_status = 'ready'
               AND p.dimension = %s AND (%s OR p.embedding_kind = ANY(%s::text[]))""",
            (list(item_ids), int(dimension), not kinds, list(kinds)),
            binary=True,
        ).fetchall()
        valid = [(row["item_id"], row["vector_blob"]) for row in rows
                 if len(row["vector_blob"]) == dimension * 4]
        if not valid:
            return (), None
        keys, blobs = zip(*valid, strict=True)
        return keys, np.frombuffer(b"".join(blobs), dtype=np.float32).reshape(len(keys), dimension)

    def score_items_many(
        self,
        query_vectors,
        allowed_item_ids: Sequence[str],
        *,
        allowed_embedding_kinds: Sequence[str] = (),
    ) -> dict[str, tuple[float, ...]]:
        """Score a query matrix, optionally restricting evidence modalities."""
        import numpy as np

        item_ids = tuple(dict.fromkeys(allowed_item_ids))
        if not item_ids:
            return {}
        queries = np.asarray(query_vectors, dtype=np.float32)
        if queries.ndim != 2 or queries.shape[0] == 0:
            raise ValueError("Query vectors must be a non-empty matrix")
        norms = np.linalg.norm(queries, axis=1, keepdims=True)
        if np.any(norms <= 1e-12):
            raise ValueError("Query vectors must be non-zero")
        queries = queries / norms
        keys, matrix = self._matrix(item_ids, queries.shape[1], allowed_embedding_kinds)
        if not keys:
            return {}
        scores = np.einsum("ij,kj->ik", matrix, queries)
        return dict(zip(keys, map(tuple, scores.tolist()), strict=True))
