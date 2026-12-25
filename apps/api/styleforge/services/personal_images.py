"""Validate, store, and embed user-provided wardrobe images."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from styleforge.common.errors import ErrorCode, StyleForgeError
from styleforge.repositories.database import database_session, initialize_database
from styleforge.repositories.personal_embedding_repository import (
    invalidate_personal_embeddings,
    mark_personal_embedding_failed,
)
from styleforge.repositories.wardrobe_import_repository import (
    personal_image_root,
)
from styleforge.services.personal_embeddings import embed_personal_items


MAX_IMAGE_BYTES = 20 * 1024 * 1024


def save_personal_image(root: Path, item_id: str, image_bytes: bytes) -> str:
    """Validate image bytes, save a downscaled JPEG, return the stored filename."""
    if not image_bytes:
        raise ValueError("Image is empty")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image exceeds the 20 MB limit")
    root.mkdir(parents=True, exist_ok=True)
    prefix = hashlib.sha256(item_id.encode("utf-8")).hexdigest()[:24]
    filename = f"{prefix}-{uuid.uuid4().hex}.jpg"
    destination = (root / filename).resolve()
    if not destination.is_relative_to(root):
        raise ValueError("Invalid personal image destination")

    handle = tempfile.NamedTemporaryFile(
        dir=root,
        prefix=".wardrobe-image-",
        suffix=".jpg.tmp",
        delete=False,
    )
    temporary_path = Path(handle.name)
    handle.close()
    try:
        import io
        from PIL import Image

        with Image.open(io.BytesIO(image_bytes)) as image:
            image.load()
            rgb = image.convert("RGB")
            try:
                rgb.thumbnail((2400, 2400))
                rgb.save(temporary_path, format="JPEG", quality=92, optimize=True)
            finally:
                rgb.close()
        os.replace(temporary_path, destination)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    return filename


def _discard_unreferenced(database_path, root, filename):
    # A lost commit acknowledgement is ambiguous. Never remove a published file.
    try:
        with database_session(database_path) as connection:
            in_use = connection.execute(
                "SELECT 1 FROM catalog_items WHERE relative_image_path = %s LIMIT 1",
                (filename,),
            ).fetchone()
        if not in_use:
            (root / filename).unlink(missing_ok=True)
    except Exception as error:
        logging.getLogger(__name__).warning(
            "photo_cleanup_deferred error_type=%s", type(error).__name__
        )


@contextmanager
def staged_image(database_path, root, item_id, image_bytes):
    """Publish a unique immutable file only through a committed catalog pointer."""
    filename = save_personal_image(root, item_id, image_bytes)
    try:
        yield filename
    except BaseException:
        _discard_unreferenced(database_path, root, filename)
        raise


def bind_personal_image(
    *,
    database_path: str,
    artifact_root: Path,
    user_id: str,
    item_id: str,
    image_bytes: bytes,
    model_dir: Path,
    device: str = "cuda",
    vision_client=None,
) -> dict[str, Any]:
    if not image_bytes:
        raise ValueError("Image is empty")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image exceeds the 20 MB limit")
    initialize_database(database_path)
    with database_session(database_path) as connection:
        row = connection.execute(
            """
            SELECT c.item_id, c.image_revision, c.relative_image_path
            FROM catalog_items AS c
            JOIN personal_wardrobe_items AS p ON p.item_id = c.item_id
            WHERE c.item_id = %s AND p.user_id = %s
            """,
            (item_id, user_id),
        ).fetchone()
    if row is None:
        raise ValueError("Personal wardrobe item not found")

    revision = row["image_revision"]
    old_filename = row["relative_image_path"]
    root = personal_image_root(artifact_root, user_id)
    with staged_image(database_path, root, item_id, image_bytes) as filename:
        from styleforge.services.photo_attributes import analyze_photo
        from styleforge.repositories.lookup_profile import refresh_profiles
        from styleforge.services.catalog_attributes import parse_attributes_json

        analysis = analyze_photo(vision_client, image_bytes)
        with database_session(database_path) as connection:
            row = connection.execute(
                """
                SELECT c.name,c.color,c.description,c.features_json,c.attributes_json
                FROM catalog_items c JOIN personal_wardrobe_items p USING (item_id)
                WHERE c.item_id=%s AND p.user_id=%s AND c.image_revision=%s
                FOR UPDATE OF c
                """,
                (item_id, user_id, revision),
            ).fetchone()
            if row is None:
                raise StyleForgeError(
                    code=ErrorCode.CONFLICT,
                    status_code=409,
                    message="商品已被更新，请刷新后重新选择图片",
                )
            invalidate_personal_embeddings(connection, [item_id])
            attrs = parse_attributes_json(row["attributes_json"])
            attrs.pop("vision_analysis", None)
            name, color, description, features = (
                row["name"],
                row["color"],
                row["description"],
                row["features_json"],
            )
            if "raw_vision_type" in attrs or "confidence" in attrs:
                caption = attrs.get("description")
                if caption and name == str(caption)[:32]:
                    name = "未命名衣物"
                    if color == attrs.get("primary_color"):
                        color = ""
                    features = json.dumps(
                        [x for x in json.loads(features) if x != attrs.get("subtype")]
                    )
                if description == caption:
                    description = ""
                from styleforge.vision.clothing_analysis import ClothingAttributes, attributes_to_dict

                for key in attributes_to_dict(ClothingAttributes()):
                    attrs.pop(key, None)
            attrs.update(analysis)
            connection.execute(
                "UPDATE catalog_items SET attributes_json=%s,name=%s,color=%s,description=%s,features_json=%s WHERE item_id=%s",
                (json.dumps(attrs, ensure_ascii=False), name, color, description, features, item_id),
            )
            refresh_profiles(connection, [item_id])
            connection.execute(
                """
                UPDATE catalog_items
                SET image_filename = %s, relative_image_path = %s, image_status = 'available',
                    embedding_status = 'pending'
                WHERE item_id = %s
                """,
                (filename, filename, item_id),
            )
            connection.execute(
                """
                INSERT INTO catalog_item_images(
                    item_id, position, image_role, image_filename,
                    relative_image_path, image_status, is_primary
                ) VALUES (%s, 0, 'primary', %s, %s, 'available', 1)
                ON CONFLICT(item_id, position) DO UPDATE SET
                    image_filename = excluded.image_filename,
                    relative_image_path = excluded.relative_image_path,
                    image_status = 'available',
                    is_primary = 1
                """,
                (item_id, filename, filename),
            )

    prefix = hashlib.sha256(item_id.encode("utf-8")).hexdigest()[:24]
    if old_filename and Path(old_filename).name == old_filename and (
        old_filename == f"{prefix}.jpg" or old_filename.startswith(f"{prefix}-")
    ):
        _discard_unreferenced(database_path, root, old_filename)
    try:
        embedding = embed_personal_items(
            database_path=database_path,
            item_ids=[item_id],
            model_dir=model_dir,
            device=device,
            batch_size=1,
        )
    except Exception as error:  # noqa: BLE001 - image is durable; expose safe retry state
        with database_session(database_path) as connection:
            mark_personal_embedding_failed(connection, [item_id], expected_revisions={item_id: revision + 1})
        embedding = {
            "status": "failed",
            "error_type": type(error).__name__,
            "error_code": "PERSONAL_EMBEDDING_FAILED",
            "error": "图片已保存，但向量生成失败，可稍后重试",
            "retryable": True,
        }
    return {
        "item_id": item_id,
        "image_status": "available",
        "image_revision": revision + 1,
        "vision_status": analysis.get("vision_analysis", {}).get("status", "disabled"),
        "relative_image_path": filename,
        "embedding": embedding,
    }
