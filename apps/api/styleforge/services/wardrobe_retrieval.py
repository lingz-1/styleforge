"""Lazy hybrid retrieval over one user's wardrobe allow-list."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any, Callable, Literal, Sequence

from styleforge.services.query_batch import QueryBatch
from styleforge.core.categories import infer_slot
from styleforge.core.slots import base_slot
from styleforge.integrations.embeddings.text_embedder import TextEmbedder
from styleforge.repositories.personal_embedding_repository import PersonalEmbeddingStore
from styleforge.services.catalog_vector_store import CatalogVectorStore, normalize_relevance


_SLOT_ALIASES: tuple[tuple[str, str, str], ...] = (
    ("运动鞋", "sneakers", "footwear"),
    ("乐福鞋", "loafers", "footwear"),
    ("高跟鞋", "heels", "footwear"),
    ("靴", "boots", "footwear"),
    ("鞋", "shoes", "footwear"),
    ("衬衫", "shirt blouse", "top"),
    ("毛衣", "sweater knitwear", "top"),
    ("上衣", "top blouse", "top"),
    ("牛仔裤", "jeans", "bottom"),
    ("裤", "pants trousers", "bottom"),
    ("半身裙", "skirt", "bottom"),
    ("裙子", "skirt", "bottom"),
    ("外套", "coat jacket", "outerwear"),
    ("大衣", "coat", "outerwear"),
    ("风衣", "trench coat", "outerwear"),
    ("连衣裙", "dress", "one_piece"),
    ("包", "handbag bag", "bag"),
    ("帽", "hat", "accessory"),
    ("配饰", "fashion accessory", "accessory"),
    ("sneaker", "sneakers", "footwear"),
    ("shoe", "shoes", "footwear"),
    ("boot", "boots", "footwear"),
    ("shirt", "shirt blouse", "top"),
    ("sweater", "sweater knitwear", "top"),
    ("top", "top blouse", "top"),
    ("jeans", "jeans", "bottom"),
    ("pants", "pants trousers", "bottom"),
    ("trousers", "pants trousers", "bottom"),
    ("skirt", "skirt", "bottom"),
    ("coat", "coat jacket", "outerwear"),
    ("jacket", "coat jacket", "outerwear"),
    ("dress", "dress", "one_piece"),
    ("bag", "handbag bag", "bag"),
)

_ATTRIBUTE_ALIASES: tuple[tuple[str, str], ...] = (
    ("白色", "white"),
    ("黑色", "black"),
    ("灰色", "gray"),
    ("蓝色", "blue"),
    ("红色", "red"),
    ("绿色", "green"),
    ("棕色", "brown"),
    ("米色", "beige"),
    ("正式", "formal tailored"),
    ("休闲", "casual"),
    ("通勤", "business casual workwear"),
    ("会议", "business casual workwear tailored shirt blouse trousers loafer blazer"),
    ("开会", "business casual workwear tailored shirt blouse trousers loafer blazer"),
    ("聚餐", "dinner smart casual evening"),
    ("久站", "comfortable padded flat loafer"),
    ("专业", "professional business tailored"),
    ("利落", "tailored minimal clean"),
    ("复古", "vintage retro"),
    ("简约", "minimalist"),
    ("保暖", "warm insulated"),
    ("防水", "waterproof"),
)

_GENERIC_TERMS = {"a", "an", "the", "fashion", "item", "outfit", "wear"}


@dataclass(frozen=True, slots=True)
class WardrobeRetrievalOutcome:
    item_ids: list[str]
    matched: int
    mode: Literal["keyword", "semantic", "hybrid"]
    semantic_available: bool
    final_scores: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class VisualColorPrediction:
    color: str
    score: float
    margin: float


@dataclass(frozen=True, slots=True)
class VisualColorInferenceOutcome:
    predictions: dict[str, VisualColorPrediction]
    attempted: int
    min_margin: float
    errors: tuple[str, ...] = ()


_VISUAL_COLOR_LABELS: tuple[str, ...] = (
    "black",
    "white",
    "gray",
    "beige",
    "brown",
    "navy",
    "blue",
    "green",
    "red",
    "orange",
    "pink",
    "purple",
    "yellow",
    "gold",
    "silver",
    "khaki",
    "cream",
    "ivory",
)
_UNKNOWN_COLORS = frozenset({"", "unknown", "未知", "unspecified", "n/a"})


def _contains(text: str, alias: str) -> bool:
    if alias.isascii():
        return bool(re.search(rf"\b{re.escape(alias)}s?\b", text))
    return alias in text


def _expanded_query(query: str) -> tuple[str, set[str]]:
    normalized = query.strip().lower()
    expansions: list[str] = []
    slots: set[str] = set()
    for alias, expansion, slot in _SLOT_ALIASES:
        if _contains(normalized, alias):
            expansions.append(expansion)
            slots.add(slot)
    for alias, expansion in _ATTRIBUTE_ALIASES:
        if alias in normalized:
            expansions.append(expansion)
    return " ".join(dict.fromkeys([normalized, *expansions])).strip(), slots


def _keyword_scores(query: str, items: Sequence[Any]) -> dict[str, float]:
    terms = {
        term
        for term in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]{2,}", query.lower())
        if term not in _GENERIC_TERMS
    }
    # Chinese requests are often unsegmented full sentences. Preserve known
    # garment/attribute phrases as independent terms so keyword-only fallback
    # can still match "帮我换双运动鞋" against an item named "白色运动鞋".
    terms.update(
        alias
        for alias, _expansion, _slot in _SLOT_ALIASES
        if not alias.isascii() and alias in query
    )
    terms.update(
        alias
        for alias, _expansion in _ATTRIBUTE_ALIASES
        if not alias.isascii() and alias in query
    )
    if not terms:
        return {}
    scores: dict[str, float] = {}
    for item in items:
        features = " ".join(str(value) for value in getattr(item, "features", ()) or ())
        haystack = " ".join(
            str(value or "")
            for value in (
                getattr(item, "name", ""),
                getattr(item, "item_type", ""),
                getattr(item, "main_category", ""),
                getattr(item, "subtype", ""),
                getattr(item, "color", ""),
                getattr(item, "description", ""),
                getattr(item, "visual_description", ""),
                features,
            )
        ).lower()
        score = float(sum(term in haystack for term in terms))
        if score > 0:
            scores[str(item.item_id)] = score
    return scores


def keyword_retrieve_wardrobe(
    query: str,
    wardrobe_items: Sequence[Any],
    *,
    limit: int,
) -> WardrobeRetrievalOutcome:
    """Lightweight request-scoped retrieval without loading vector models."""
    normalized = (query or "").strip()[:200]
    cap = max(1, limit)
    expanded, requested_slots = _expanded_query(normalized)
    pool = list(wardrobe_items)
    if requested_slots:
        pool = [
            item
            for item in pool
            if base_slot(infer_slot(str(item.item_type))) in requested_slots
        ]
    scores = _keyword_scores(expanded, pool)
    if scores:
        ranked = sorted(scores, key=lambda item_id: (-scores[item_id], item_id))
    elif requested_slots:
        # A named slot is still a grounded retrieval constraint. Returning its
        # bounded contents lets the Agent make the semantic choice instead of
        # forcing another model/tool round solely because metadata is sparse.
        ranked = sorted(str(item.item_id) for item in pool)
    else:
        ranked = []
    return WardrobeRetrievalOutcome(
        item_ids=ranked[:cap],
        matched=len(ranked),
        mode="keyword",
        semantic_available=False,
        final_scores={item_id: scores.get(item_id, 0.0) for item_id in ranked},
        diagnostics={
            "pool_count": len(pool),
            "keyword_scored": len(scores),
            "semantic_scored": 0,
            "requested_slots": sorted(requested_slots),
            "errors": [],
        },
    )


def balanced_keyword_candidate_ids(
    query: str,
    wardrobe_items: Sequence[Any],
    *,
    per_slot: int = 2,
    limit: int = 16,
) -> list[str]:
    """Build a small slot-balanced candidate slate without vector inference."""
    expanded, _ = _expanded_query((query or "").strip()[:200])
    scores = _keyword_scores(expanded, wardrobe_items)
    slot_order = (
        "top",
        "bottom",
        "one_piece",
        "footwear",
        "outerwear",
        "bag",
        "accessory",
    )
    by_slot: dict[str, list[Any]] = {slot: [] for slot in slot_order}
    for item in wardrobe_items:
        slot = base_slot(infer_slot(str(getattr(item, "item_type", ""))))
        if slot in by_slot:
            by_slot[slot].append(item)
    selected: list[str] = []
    for slot in slot_order:
        ranked = sorted(
            by_slot[slot],
            key=lambda item: (-scores.get(str(item.item_id), 0.0), str(item.item_id)),
        )
        selected.extend(str(item.item_id) for item in ranked[: max(1, per_slot)])
    return list(dict.fromkeys(selected))[: max(1, limit)]


class WardrobeHybridRetriever:
    """Combine FashionCLIP and keyword scores without leaving the allow-list."""

    def __init__(
        self,
        *,
        embedding_dir: Path,
        model_dir: Path,
        text_embedder: Any | None = None,
        embedder_factory: Callable[[], Any] | None = None,
        catalog_store_factory: Callable[[], Any] | None = None,
        personal_store_factory: Callable[[Any], Any] | None = None,
    ) -> None:
        self.embedding_dir = embedding_dir.resolve()
        self.model_dir = model_dir.resolve()
        self._embedder = text_embedder
        self._embedder_factory = embedder_factory or self._load_default_embedder
        self._catalog_store_factory = catalog_store_factory or (
            lambda: CatalogVectorStore(self.embedding_dir)
        )
        self._personal_store_factory = personal_store_factory or PersonalEmbeddingStore
        self._catalog_store: Any | None = None
        self._load_attempted = text_embedder is not None
        self._catalog_load_attempted = False
        self._load_error = ""
        self._load_lock = Lock()
        self._inference_lock = Lock()
        self._query_batch = QueryBatch(2)
        self._visual_color_vectors: Any | None = None

    @property
    def available(self) -> bool:
        return self._embedder is not None

    @property
    def load_error(self) -> str:
        return self._load_error

    def attach_text_embedder(self, embedder: Any | None) -> bool:
        """Reuse an already-loaded encoder without triggering model loading."""
        if embedder is None:
            return False
        with self._load_lock:
            if self._load_attempted:
                return self._embedder is embedder
            self._embedder = embedder
            self._load_attempted = True
            return True

    def runtime_status(self) -> dict[str, Any]:
        """Return safe process-local state without loading a model or index."""
        with self._load_lock:
            return {
                "strategy": "fashionclip_hybrid_with_keyword_fallback",
                "model_load_attempted": self._load_attempted,
                "model_loaded": self._embedder is not None,
                "catalog_index_load_attempted": self._catalog_load_attempted,
                "catalog_index_loaded": self._catalog_store is not None,
                "degraded": bool(
                    (self._load_attempted and self._embedder is None)
                    or (
                        self._catalog_load_attempted
                        and self._catalog_store is None
                    )
                ),
                "last_error": self._load_error,
            }

    def warmup(self) -> dict[str, Any]:
        """Load the local encoder/index and run one tiny inference before traffic."""
        started_at = perf_counter()
        errors: list[str] = []
        embedder, _catalog_store = self._ensure_runtime()
        if embedder is not None:
            try:
                with self._inference_lock:
                    self._encode(embedder, "a coordinated fashion outfit")
            except Exception as error:
                errors.append(type(error).__name__)
        status = self.runtime_status()
        return {
            **status,
            "ready": embedder is not None and not errors,
            "warmup_ms": round((perf_counter() - started_at) * 1000.0, 2),
            "warmup_errors": sorted(set(errors)),
        }

    def _load_default_embedder(self) -> Any:
        try:
            return TextEmbedder(self.model_dir, device="cuda", precision="float16")
        except Exception:
            return TextEmbedder(self.model_dir, device="cpu", precision="float32")

    def _ensure_runtime(self) -> tuple[Any | None, Any | None]:
        with self._load_lock:
            if not self._load_attempted:
                self._load_attempted = True
                try:
                    self._embedder = self._embedder_factory()
                except Exception as error:
                    self._load_error = type(error).__name__
                    self._embedder = None
            if self._embedder is not None and not self._catalog_load_attempted:
                self._catalog_load_attempted = True
                try:
                    self._catalog_store = self._catalog_store_factory()
                except Exception as error:
                    # Personal vectors can still provide semantic retrieval.
                    self._load_error = type(error).__name__
            return self._embedder, self._catalog_store

    @staticmethod
    def _encode(embedder: Any, query: str) -> Any:
        if hasattr(embedder, "embed_texts"):
            return embedder.embed_texts([query])[0]
        return embedder.encode_texts([query])[0]

    @staticmethod
    def _encode_many(embedder: Any, queries: Sequence[str]) -> Any:
        """Encode several retrieval prompts in one model forward pass."""
        if hasattr(embedder, "embed_texts"):
            return embedder.embed_texts(list(queries))
        return embedder.encode_texts(list(queries))

    def infer_item_colors(
        self,
        items: Sequence[Any],
        *,
        connection: Any | None,
        min_margin: float = 0.05,
    ) -> VisualColorInferenceOutcome:
        """Infer only high-confidence missing colors from existing image vectors.

        The conservative margin was selected on frozen real Polyvore fixtures:
        lower-confidence predictions remain unknown. Personal text-fallback
        vectors are deliberately excluded to avoid laundering names into
        purported visual evidence.
        """
        targets = [
            item
            for item in items
            if str(getattr(item, "color", "") or "").strip().lower()
            in _UNKNOWN_COLORS
        ]
        if not targets:
            return VisualColorInferenceOutcome({}, 0, min_margin)
        allowed_ids = [str(item.item_id) for item in targets]
        errors: list[str] = []
        embedder, catalog_store = self._ensure_runtime()
        if embedder is None:
            return VisualColorInferenceOutcome(
                {}, len(targets), min_margin, tuple(filter(None, [self._load_error]))
            )
        try:
            query_vectors = self._visual_color_vectors
            if query_vectors is None:
                with self._inference_lock:
                    if self._visual_color_vectors is None:
                        self._visual_color_vectors = self._encode_many(
                            embedder,
                            [
                                f"a photo of a {color} fashion item"
                                for color in _VISUAL_COLOR_LABELS
                            ],
                        )
                    query_vectors = self._visual_color_vectors
        except Exception as error:
            return VisualColorInferenceOutcome(
                {}, len(targets), min_margin, (type(error).__name__,)
            )

        scores_by_id: dict[str, tuple[float, ...]] = {}
        if catalog_store is not None and hasattr(catalog_store, "score_items_many"):
            try:
                scores_by_id.update(
                    catalog_store.score_items_many(query_vectors, allowed_ids)
                )
            except Exception as error:
                errors.append(type(error).__name__)
        if connection is not None:
            try:
                personal_store = self._personal_store_factory(connection)
                score_many = getattr(personal_store, "score_items_many", None)
                if score_many is not None:
                    personal_scores = score_many(
                        query_vectors,
                        allowed_ids,
                        allowed_embedding_kinds=("image",),
                    )
                    for item_id, values in personal_scores.items():
                        existing = scores_by_id.get(item_id)
                        if existing is None or max(values) > max(existing):
                            scores_by_id[item_id] = values
            except Exception as error:
                errors.append(type(error).__name__)

        predictions: dict[str, VisualColorPrediction] = {}
        for item_id, values in scores_by_id.items():
            if len(values) != len(_VISUAL_COLOR_LABELS):
                errors.append("ColorScoreDimensionMismatch")
                continue
            ranked = sorted(
                enumerate(values), key=lambda pair: (-pair[1], pair[0])
            )
            best_index, best_score = ranked[0]
            margin = float(best_score - ranked[1][1])
            if margin + 1e-12 < min_margin:
                continue
            predictions[item_id] = VisualColorPrediction(
                color=_VISUAL_COLOR_LABELS[best_index],
                score=round(float(best_score), 6),
                margin=round(margin, 6),
            )
        return VisualColorInferenceOutcome(
            predictions=predictions,
            attempted=len(targets),
            min_margin=min_margin,
            errors=tuple(sorted(set(filter(None, [self._load_error, *errors])))),
        )

    def search_facets(self, query, probes, pool, *, connection):
        """Rank the base query and each independent condition in one forward pass."""
        queries = list(dict.fromkeys([query, *probes]))
        outcomes = self.search_many(
            queries, [pool] * len(queries), connection=connection, limit=len(pool),
        )
        by_query = dict(zip(queries, outcomes, strict=True))
        return by_query[query], [by_query[q] for q in probes]

    def search_many(
        self,
        queries: Sequence[str],
        wardrobe_groups: Sequence[Sequence[Any]],
        *,
        connection: Any | None,
        limit: int,
    ) -> list[WardrobeRetrievalOutcome]:
        """Run independent allow-listed searches with one text-encoding batch.

        Compatibility analysis queries one complementary garment slot at a
        time. Batching those prompts avoids repeating FashionCLIP inference
        while preserving the same per-query ranking contract as ``search``.
        """
        if len(queries) != len(wardrobe_groups):
            raise ValueError("queries and wardrobe_groups must have equal length")
        if not queries:
            return []

        cap = max(1, limit)
        prepared: list[dict[str, Any]] = []
        for query, group in zip(queries, wardrobe_groups, strict=True):
            normalized = (query or "").strip()[:200]
            expanded, query_inferred_slots = _expanded_query(normalized)
            pool = list(group)
            # Groups are the caller's explicit candidate scope. Context and
            # anchor names in the query must not exclude complementary slots.
            requested_slots = {base_slot(infer_slot(str(item.item_type))) for item in pool}
            keyword_raw = _keyword_scores(expanded, pool)
            keyword_high = max(keyword_raw.values(), default=0.0)
            prepared.append(
                {
                    "normalized": normalized,
                    "expanded": expanded,
                    "requested_slots": requested_slots,
                    "query_inferred_slots": query_inferred_slots,
                    "pool": pool,
                    "allowed_ids": [str(item.item_id) for item in pool],
                    "keyword_norm": {
                        item_id: score / keyword_high
                        for item_id, score in keyword_raw.items()
                        if keyword_high > 0
                    },
                }
            )

        errors: list[str] = []
        vectors: Any = []
        encoding = {}
        embedder, catalog_store = self._ensure_runtime()
        encodable = [
            item for item in prepared if item["normalized"] and item["pool"]
        ]
        if embedder is not None and encodable:
            try:
                vectors, encoding = self._query_batch.encode_group(
                    [f"a fashion item {item['expanded']}" for item in encodable],
                    lambda texts: self._encode_many(embedder, texts),
                    self._inference_lock,
                )
            except Exception as error:
                errors.append(type(error).__name__)
                vectors = []

        vector_by_index: dict[int, Any] = {}
        if len(vectors) == len(encodable):
            encoded_index = 0
            for index, item in enumerate(prepared):
                if item["normalized"] and item["pool"]:
                    vector_by_index[index] = vectors[encoded_index]
                    encoded_index += 1

        personal_store = None
        if connection is not None:
            try:
                personal_store = self._personal_store_factory(connection)
            except Exception as error:
                errors.append(type(error).__name__)

        # Share a single database read for facets with the same allow-list.
        shared_scores = None
        if (
            len(prepared) > 1 and len(vector_by_index) == len(prepared)
            and all(part["allowed_ids"] == prepared[0]["allowed_ids"] for part in prepared)
            and isinstance(personal_store, PersonalEmbeddingStore)
        ):
            try:
                shared_scores = personal_store.score_items_many(vectors, prepared[0]["allowed_ids"])
            except Exception as error:
                errors.append(type(error).__name__)

        outcomes: list[WardrobeRetrievalOutcome] = []
        for index, item in enumerate(prepared):
            allowed_ids = item["allowed_ids"]
            allowed = set(allowed_ids)
            semantic_raw: dict[str, float] = {}
            local_errors = list(errors)
            vector = vector_by_index.get(index)
            if vector is not None and catalog_store is not None:
                try:
                    semantic_raw.update(catalog_store.score_items(vector, allowed_ids))
                except Exception as error:
                    local_errors.append(type(error).__name__)
            if vector is not None and personal_store is not None:
                try:
                    values = (
                        ((uid, scores[index]) for uid, scores in shared_scores.items())
                        if shared_scores is not None else personal_store.score_items(vector, allowed_ids).items()
                    )
                    for item_id, score in values:
                        if item_id in allowed:
                            semantic_raw[item_id] = max(
                                semantic_raw.get(item_id, score), score
                            )
                except Exception as error:
                    local_errors.append(type(error).__name__)
            semantic_raw = {
                item_id: score
                for item_id, score in semantic_raw.items()
                if item_id in allowed
            }
            semantic_norm = {
                item_id: score / 100.0
                for item_id, score in normalize_relevance(semantic_raw).items()
            }
            keyword_norm = item["keyword_norm"]
            if semantic_norm:
                combined = {
                    item_id: 0.85 * semantic_norm.get(item_id, 0.0)
                    + 0.15 * keyword_norm.get(item_id, 0.0)
                    for item_id in semantic_norm.keys() | keyword_norm.keys()
                }
                mode = "hybrid" if keyword_norm else "semantic"
            else:
                combined = dict(keyword_norm)
                mode = "keyword"
            scope_fill = not combined and bool(allowed_ids)
            if scope_fill:
                # The caller already supplied an explicit, allow-listed slot
                # group. Sparse metadata or a missing vector runtime must not
                # turn that valid candidate scope into a false empty result.
                combined = {item_id: 0.0 for item_id in allowed_ids}
            ranked = sorted(combined, key=lambda item_id: (-combined[item_id], item_id))
            outcomes.append(
                WardrobeRetrievalOutcome(
                    item_ids=ranked[:cap],
                    matched=len(combined),
                    mode=mode,
                    semantic_available=bool(semantic_norm),
                    final_scores=combined,
                    diagnostics={
                        "pool_count": len(item["pool"]),
                        "keyword_scored": len(keyword_norm),
                        "semantic_scored": len(semantic_norm),
                        "requested_slots": sorted(item["requested_slots"]),
                        "query_inferred_slots": sorted(item["query_inferred_slots"]),
                        "scope_source": "explicit_group",
                        "scope_fill": scope_fill,
                        "errors": sorted(
                            set(filter(None, [self._load_error, *local_errors]))
                        ),
                        "batched": True,
                        "encoding": encoding,
                    },
                )
            )
        return outcomes

    def search(
        self,
        query: str,
        wardrobe_items: Sequence[Any],
        *,
        connection: Any | None,
        limit: int,
    ) -> WardrobeRetrievalOutcome:
        normalized = (query or "").strip()[:200]
        cap = max(1, limit)
        if not normalized or not wardrobe_items:
            return WardrobeRetrievalOutcome(
                [],
                0,
                "keyword",
                self.available,
                diagnostics={
                    "pool_count": len(wardrobe_items),
                    "keyword_scored": 0,
                    "semantic_scored": 0,
                    "requested_slots": [],
                    "errors": [],
                    "empty_reason": (
                        "empty_query" if not normalized else "empty_wardrobe"
                    ),
                },
            )

        expanded, requested_slots = _expanded_query(normalized)
        pool = list(wardrobe_items)
        if requested_slots:
            pool = [
                item
                for item in pool
                if base_slot(infer_slot(str(item.item_type))) in requested_slots
            ]
        if not pool:
            return WardrobeRetrievalOutcome(
                item_ids=[],
                matched=0,
                mode="keyword",
                semantic_available=self.available,
                diagnostics={
                    "pool_count": 0,
                    "keyword_scored": 0,
                    "semantic_scored": 0,
                    "requested_slots": sorted(requested_slots),
                    "errors": [],
                },
            )
        allowed_ids = [str(item.item_id) for item in pool]
        allowed = set(allowed_ids)
        keyword_raw = _keyword_scores(expanded, pool)
        keyword_high = max(keyword_raw.values(), default=0.0)
        keyword_norm = {
            item_id: score / keyword_high
            for item_id, score in keyword_raw.items()
            if keyword_high > 0
        }

        semantic_raw: dict[str, float] = {}
        encoding = {}
        errors: list[str] = []
        embedder, catalog_store = self._ensure_runtime()
        if embedder is not None:
            try:
                vector, encoding = self._query_batch.encode(
                    f"a fashion item {expanded}",
                    lambda texts: self._encode_many(embedder, texts),
                    self._inference_lock,
                )
            except Exception as error:
                errors.append(type(error).__name__)
                vector = None
            if vector is not None and catalog_store is not None:
                try:
                    semantic_raw.update(catalog_store.score_items(vector, allowed_ids))
                except Exception as error:
                    errors.append(type(error).__name__)
            if vector is not None and connection is not None:
                try:
                    personal_store = self._personal_store_factory(connection)
                    for item_id, score in personal_store.score_items(
                        vector, allowed_ids
                    ).items():
                        if item_id in allowed:
                            semantic_raw[item_id] = max(
                                semantic_raw.get(item_id, score), score
                            )
                except Exception as error:
                    errors.append(type(error).__name__)
        semantic_raw = {
            item_id: score
            for item_id, score in semantic_raw.items()
            if item_id in allowed
        }
        semantic_norm = {
            item_id: score / 100.0
            for item_id, score in normalize_relevance(semantic_raw).items()
        }

        combined: dict[str, float] = {}
        if semantic_norm:
            for item_id in semantic_norm.keys() | keyword_norm.keys():
                combined[item_id] = (
                    0.85 * semantic_norm.get(item_id, 0.0)
                    + 0.15 * keyword_norm.get(item_id, 0.0)
                )
            mode = "hybrid" if keyword_norm else "semantic"
        else:
            combined = dict(keyword_norm)
            mode = "keyword"

        ranked = sorted(combined, key=lambda item_id: (-combined[item_id], item_id))
        diagnostics = {
            "encoding": encoding,
            "pool_count": len(pool),
            "keyword_scored": len(keyword_norm),
            "semantic_scored": len(semantic_norm),
            "requested_slots": sorted(requested_slots),
            "errors": sorted(set(filter(None, [self._load_error, *errors]))),
        }
        return WardrobeRetrievalOutcome(
            item_ids=ranked[:cap],
            matched=len(combined),
            mode=mode,
            semantic_available=bool(semantic_norm),
            final_scores=combined,
            diagnostics=diagnostics,
        )
