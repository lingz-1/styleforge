"""Read-only resolution of catalog images for multimodal agent calls."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any

from styleforge.repositories.dataset_source_repository import get_source_image_root
from styleforge.repositories.wardrobe_import_repository import personal_image_root


def load_catalog_image(
    connection: Any,
    item: Any,
    *,
    user_id: str,
    artifact_root: Path,
    fallback_image_root: Path | None,
) -> bytes | None:
    """Load one image without ever writing to the source dataset roots."""

    image_status = getattr(item, "image_status", "")
    if str(getattr(image_status, "value", image_status)).casefold() != "available":
        return None
    relative = str(getattr(item, "relative_image_path", "") or "").strip()
    if not relative:
        return None
    roots: list[Path] = []
    source = str(getattr(item, "source", "") or "")
    registered = get_source_image_root(connection, source)
    if registered is not None:
        roots.append(registered)
    elif source == "polyvore" and fallback_image_root is not None:
        roots.append(fallback_image_root)
    roots.append(personal_image_root(artifact_root, user_id))
    relative_path = PurePosixPath(relative)
    for root in roots:
        resolved_root = root.resolve()
        candidate = resolved_root.joinpath(*relative_path.parts).resolve()
        if not candidate.is_relative_to(resolved_root):
            continue
        try:
            if candidate.is_file():
                return candidate.read_bytes()
        except OSError:
            continue
    return None


__all__ = ["load_catalog_image"]
