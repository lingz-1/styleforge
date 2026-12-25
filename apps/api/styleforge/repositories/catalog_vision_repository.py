"""Persistence and resumability for visual analysis of catalog images."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from styleforge.repositories.database import Connection, Row


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def analysis_is_current(
    connection: Connection,
    *,
    item_id: str,
    image_sha256: str,
    model: str,
    prompt_version: str,
) -> bool:
    row = connection.execute(
        """
        SELECT status, image_sha256, model, prompt_version
        FROM catalog_vision_analyses WHERE item_id = %s
        """,
        (item_id,),
    ).fetchone()
    return bool(
        row is not None
        and row["status"] == "completed"
        and row["image_sha256"] == image_sha256
        and row["model"] == model
        and row["prompt_version"] == prompt_version
    )


def begin_analysis(
    connection: Connection,
    *,
    item_id: str,
    image_sha256: str,
    model: str,
    prompt_version: str,
) -> None:
    now = _now()
    connection.execute(
        """
        INSERT INTO catalog_vision_analyses(
            item_id, status, image_sha256, model, prompt_version,
            attempt_count, started_at, updated_at
        ) VALUES (%s, 'running', %s, %s, %s, 1, %s, %s)
        ON CONFLICT(item_id) DO UPDATE SET
            status = 'running',
            image_sha256 = excluded.image_sha256,
            model = excluded.model,
            prompt_version = excluded.prompt_version,
            attributes_json = '{}',
            confidence = 0,
            attempt_count = catalog_vision_analyses.attempt_count + 1,
            latency_ms = 0,
            error_code = '',
            error_message = '',
            started_at = excluded.started_at,
            updated_at = excluded.updated_at,
            completed_at = NULL
        """,
        (item_id, image_sha256, model, prompt_version, now, now),
    )


def complete_analysis(
    connection: Connection,
    *,
    item_id: str,
    attributes: dict[str, Any],
    model: str,
    prompt_version: str,
    image_sha256: str,
    latency_ms: float,
) -> None:
    now = _now()
    try:
        confidence = max(0.0, min(1.0, float(attributes.get("confidence") or 0.0)))
    except (TypeError, ValueError):
        confidence = 0.0
    encoded = json.dumps(attributes, ensure_ascii=False)
    connection.execute(
        """
        UPDATE catalog_vision_analyses SET
            status = 'completed', attributes_json = %s, confidence = %s,
            latency_ms = %s, error_code = '', error_message = '',
            updated_at = %s, completed_at = %s
        WHERE item_id = %s
        """,
        (encoded, confidence, max(0.0, latency_ms), now, now, item_id),
    )

    row = connection.execute(
        "SELECT attributes_json FROM catalog_items WHERE item_id = %s FOR UPDATE",
        (item_id,),
    ).fetchone()
    current: dict[str, Any] = {}
    if row is not None:
        try:
            decoded = json.loads(row["attributes_json"] or "{}")
            if isinstance(decoded, dict):
                current = decoded
        except (TypeError, json.JSONDecodeError):
            pass
    current["vision_analysis"] = {
        "schema_version": "styleforge.catalog-vision.v1",
        "model": model,
        "prompt_version": prompt_version,
        "image_sha256": image_sha256,
        "confidence": confidence,
        "analyzed_at": now,
        "attributes": attributes,
    }
    connection.execute(
        "UPDATE catalog_items SET attributes_json = %s WHERE item_id = %s",
        (json.dumps(current, ensure_ascii=False), item_id),
    )
    from styleforge.repositories.lookup_profile import refresh_profiles
    refresh_profiles(connection, [item_id])


def fail_analysis(
    connection: Connection,
    *,
    item_id: str,
    error_code: str,
    error_message: str,
    latency_ms: float,
) -> None:
    connection.execute(
        """
        UPDATE catalog_vision_analyses SET
            status = 'failed', latency_ms = %s, error_code = %s,
            error_message = %s, updated_at = %s, completed_at = NULL
        WHERE item_id = %s
        """,
        (
            max(0.0, latency_ms),
            error_code[:100],
            error_message[:1000],
            _now(),
            item_id,
        ),
    )


def analysis_counts(connection: Connection) -> dict[str, int]:
    counts = {"pending": 0, "running": 0, "completed": 0, "failed": 0}
    for row in connection.execute(
        "SELECT status, COUNT(*) AS count FROM catalog_vision_analyses GROUP BY status"
    ):
        counts[row["status"]] = row["count"]
    return counts


def get_analysis(connection: Connection, item_id: str) -> Row | None:
    return connection.execute(
        "SELECT * FROM catalog_vision_analyses WHERE item_id = %s", (item_id,)
    ).fetchone()
