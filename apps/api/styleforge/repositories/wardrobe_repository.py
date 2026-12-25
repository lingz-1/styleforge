"""User wardrobe persistence backed by catalog item references."""

from __future__ import annotations

import json
from styleforge.repositories.database import Connection, Row
from collections.abc import Iterable
from datetime import datetime, timezone

from styleforge.core.categories import infer_slot
from styleforge.core.schemas import CatalogItem, EmbeddingStatus, ImageStatus
from styleforge.services.catalog_attributes import effective_catalog_facts


def add_items(
    connection: Connection,
    user_id: str,
    item_ids: Iterable[str],
) -> int:
    unique_ids = tuple(dict.fromkeys(item_ids))
    if not unique_ids:
        return 0
    placeholders = ",".join("%s" for _ in unique_ids)
    existing_ids = {
        row[0]
        for row in connection.execute(
            f"SELECT item_id FROM catalog_items WHERE item_id IN ({placeholders})",  # noqa: S608
            unique_ids,
        )
    }
    missing = set(unique_ids) - existing_ids
    if missing:
        sample = ", ".join(sorted(missing)[:5])
        raise ValueError(f"Catalog item IDs not found: {sample}")
    added_at = datetime.now(timezone.utc).isoformat()
    connection.executemany(
        """
        INSERT INTO wardrobe_items(user_id, item_id, active, added_at)
        VALUES (%s, %s, 1, %s)
        ON CONFLICT(user_id, item_id) DO UPDATE SET active = 1
        """,
        ((user_id, item_id, added_at) for item_id in unique_ids),
    )
    return len(unique_ids)


def deactivate_all_items(connection: Connection, user_id: str) -> int:
    cursor = connection.execute(
        "UPDATE wardrobe_items SET active = 0 WHERE user_id = %s AND active = 1",
        (user_id,),
    )
    return cursor.rowcount


# A stale wardrobe link does not establish ownership of a private catalog row.
_VISIBLE_WARDROBE = """
    FROM wardrobe_items w
    JOIN catalog_items c ON c.item_id = w.item_id
    LEFT JOIN personal_wardrobe_items p ON p.item_id = c.item_id
    WHERE w.user_id = %s AND w.active = 1
      AND (p.user_id = w.user_id OR (
          p.item_id IS NULL AND NOT starts_with(lower(c.source), 'personal-')
      ))
"""


def list_visible_item_rows(
    connection: Connection, user_id: str, *, by_type: bool = False, item_types=None,
) -> list[Row]:
    order = " ORDER BY c.item_type, c.item_id" if by_type else " ORDER BY c.item_id"
    params: list[object] = [user_id]
    clause = ""
    if item_types is not None:
        clause = " AND lower(trim(translate(c.item_type, '-_', '  '))) = ANY(%s::text[])"
        params.append(sorted(item_types))
    return connection.execute(
        "SELECT c.* " + _VISIBLE_WARDROBE + clause + order, params,
    ).fetchall()


def visible_item_name(connection: Connection, user_id: str, item_id: str) -> str | None:
    row = connection.execute(
        "SELECT c.name " + _VISIBLE_WARDROBE + " AND c.item_id = %s",
        (user_id, item_id),
    ).fetchone()
    return row["name"] if row else None


def list_items(connection: Connection, user_id: str, *, item_types=None) -> list[CatalogItem]:
    rows = list_visible_item_rows(connection, user_id, item_types=item_types)
    from styleforge.repositories.lookup_profile import read_profile
    items: list[CatalogItem] = []
    for row in rows:
        features = tuple(json.loads(row["features_json"] or "[]"))
        facts = effective_catalog_facts(
            color=row["color"],
            features=features,
            attributes_json=row["attributes_json"],
        )
        items.append(CatalogItem(
            item_id=row["item_id"],
            source=row["source"],
            gender=row["gender"],
            item_type=row["item_type"],
            main_category=row["main_category"],
            name=row["name"],
            color=facts.color,
            description=row["description"],
            features=facts.features,
            image_filename=row["image_filename"],
            relative_image_path=row["relative_image_path"],
            image_status=ImageStatus(row["image_status"]),
            embedding_status=EmbeddingStatus(row["embedding_status"]),
            raw_json_hash=row["raw_json_hash"],
            dataset_item_id=row["dataset_item_id"],
            attributes=facts.attributes,
            lookup_profile=read_profile(row),
            color_source=facts.color_source,
            attribute_confidence=facts.confidence,
            feature_sources=facts.feature_sources,
            visual_description=facts.visual_description,
            color_conflict=facts.color_conflict,
        ))
    return items


def choose_demo_items(
    connection: Connection,
    item_types: Iterable[str],
    per_type: int,
) -> list[str]:
    if per_type < 1:
        raise ValueError("per_type must be positive")
    chosen: list[str] = []
    for item_type in item_types:
        chosen.extend(
            row[0]
            for row in connection.execute(
                """
                SELECT item_id FROM catalog_items
                WHERE item_type = %s AND name <> '' AND color <> ''
                ORDER BY item_id
                LIMIT %s
                """,
                (item_type, per_type),
            )
        )
    return chosen


def choose_demo_outfit_items(
    connection: Connection,
    outfit_count: int,
    split: str = "train",
) -> tuple[list[str], list[str]]:
    """Select complete real outfits so the demo wardrobe has known positive combinations."""
    if outfit_count < 1:
        raise ValueError("outfit_count must be positive")
    rows = connection.execute(
        """
        SELECT o.outfit_id, oi.item_id, c.item_type
        FROM dataset_outfits AS o
        JOIN dataset_outfit_items AS oi ON oi.outfit_id = o.outfit_id
        JOIN catalog_items AS c ON c.item_id = oi.item_id
        WHERE o.split = %s
        ORDER BY o.outfit_id, oi.position
        """,
        (split,),
    )
    selected_outfits: list[str] = []
    selected_items: list[str] = []
    current_outfit: str | None = None
    current_items: list[str] = []
    current_slots: set[str] = set()

    def accept_current() -> None:
        if current_outfit is None or len(selected_outfits) >= outfit_count:
            return
        has_separates = {"top", "bottom", "footwear"}.issubset(current_slots)
        has_one_piece = {"one_piece", "footwear"}.issubset(current_slots)
        if has_separates or has_one_piece:
            selected_outfits.append(current_outfit)
            selected_items.extend(current_items)

    for row in rows:
        outfit_id = row["outfit_id"]
        if current_outfit is not None and outfit_id != current_outfit:
            accept_current()
            if len(selected_outfits) >= outfit_count:
                break
            current_items = []
            current_slots = set()
        current_outfit = outfit_id
        current_items.append(row["item_id"])
        current_slots.add(infer_slot(row["item_type"]))
    else:
        accept_current()

    return list(dict.fromkeys(selected_items)), selected_outfits
