"""Enrich existing catalog items from their real images with a vision model.

The source datasets are read-only. Results are versioned in PostgreSQL and a
JSON run report is written under the workspace artifact directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from time import perf_counter
from typing import Any

from styleforge.common.console import configure_utf8_console
from styleforge.common.files import write_json_atomic
from styleforge.core.config import Settings
from styleforge.core.categories import infer_slot
from styleforge.repositories.catalog_vision_repository import (
    analysis_counts,
    analysis_is_current,
    begin_analysis,
    complete_analysis,
    fail_analysis,
    get_analysis,
)
from styleforge.repositories.database import connect, initialize_database
from styleforge.vision.clothing_analysis import (
    attributes_to_dict,
    build_analysis_prompt,
    parse_attributes,
)
from styleforge.vision.vision_client import VisionClient, vision_client_from_settings


@dataclass(frozen=True, slots=True)
class CatalogVisionTask:
    item_id: str
    source: str
    item_type: str
    color: str
    relative_path: str
    absolute_path: Path
    source_name: str = ""
    source_description: str = ""


@dataclass(frozen=True, slots=True)
class AnalysisResult:
    task: CatalogVisionTask
    image_sha256: str
    latency_ms: float
    attributes: dict[str, Any] | None = None
    error_code: str = ""
    error_message: str = ""
    cached: bool = False


def _prompt_version(prompt: str) -> str:
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
    return f"clothing-analysis-{digest}"


def target_data(item_type: str, name: str, description: str) -> str:
    data = json.dumps({"name": name, "catalog_type": item_type,
                       "catalog_description": description[:1200]}, ensure_ascii=False, sort_keys=True)
    return data.replace("<", "\\u003c").replace(">", "\\u003e")


def target_hash(item_type: str, name: str, description: str) -> str:
    return hashlib.sha256(target_data(item_type, name, description).encode("utf-8")).hexdigest()


def _resolve_image_path(root_value: str, relative_path: str, item_id: str) -> Path:
    root = Path(root_value).resolve()
    relative = PurePosixPath(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe image path for item {item_id}: {relative_path}")
    target = root.joinpath(*relative.parts).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Image escapes dataset root for item {item_id}")
    return target


def load_tasks(
    database_dsn: str,
    *,
    source: str | None = None,
    item_ids: tuple[str, ...] = (),
    limit: int | None = None,
    known_labels_only: bool = False,
    stratified: bool = False,
) -> list[CatalogVisionTask]:
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    connection = connect(database_dsn)
    try:
        sql = (
            "SELECT c.item_id, c.source, c.item_type, c.color, c.name, c.description, "
            "c.relative_image_path, d.image_root "
            "FROM catalog_items AS c "
            "JOIN dataset_sources AS d ON d.source = c.source "
            "WHERE c.image_status = 'available' AND c.relative_image_path <> ''"
        )
        parameters: list[Any] = []
        if source:
            sql += " AND c.source = %s"
            parameters.append(source)
        if item_ids:
            placeholders = ",".join("%s" for _ in item_ids)
            sql += f" AND c.item_id IN ({placeholders})"  # noqa: S608
            parameters.extend(item_ids)
        if known_labels_only:
            sql += (
                " AND LOWER(c.item_type) NOT IN ('', 'other', 'unknown')"
                " AND LOWER(c.color) NOT IN ('', 'other', 'unknown', 'n/a', 'none')"
            )
        sql += " ORDER BY c.source, c.item_id"
        if limit is not None and not stratified:
            sql += " LIMIT %s"
            parameters.append(limit)
        tasks = [
            CatalogVisionTask(
                item_id=row["item_id"],
                source=row["source"],
                item_type=row["item_type"],
                color=row["color"],
                source_name=row["name"],
                source_description=row["description"],
                relative_path=row["relative_image_path"],
                absolute_path=_resolve_image_path(
                    row["image_root"], row["relative_image_path"], row["item_id"]
                ),
            )
            for row in connection.execute(sql, parameters)
        ]
        return _stratified_sample(tasks, limit) if stratified and limit else tasks
    finally:
        connection.close()


def _read_image(task: CatalogVisionTask) -> tuple[bytes, str]:
    image_bytes = task.absolute_path.read_bytes()
    if not image_bytes:
        raise ValueError("image file is empty")
    return image_bytes, hashlib.sha256(image_bytes).hexdigest()


def _stratified_sample(
    tasks: list[CatalogVisionTask], limit: int
) -> list[CatalogVisionTask]:
    """Deterministic round-robin sample across garment types."""
    groups: dict[str, list[CatalogVisionTask]] = {}
    for task in tasks:
        groups.setdefault(task.item_type or "unknown", []).append(task)
    selected: list[CatalogVisionTask] = []
    depth = 0
    while len(selected) < limit:
        added = False
        for item_type in sorted(groups):
            group = groups[item_type]
            if depth < len(group):
                selected.append(group[depth])
                added = True
                if len(selected) == limit:
                    break
        if not added:
            break
        depth += 1
    return selected


def _analyze(
    client: VisionClient,
    prompt: str,
    task: CatalogVisionTask,
    image_bytes: bytes,
    image_sha256: str,
) -> AnalysisResult:
    started = perf_counter()
    try:
        target = target_data(task.item_type, task.source_name, task.source_description)
        task_prompt = prompt + "\n<catalog_target_data>\n" + target + "\n</catalog_target_data>"
        raw = client.analyze_image(image_bytes, task_prompt)
        if not isinstance(raw, dict) or not raw.get("type") or not raw.get("primary_color"):
            raise ValueError("vision response is missing required type or primary_color")
        parsed = parse_attributes(raw)
        attributes = attributes_to_dict(parsed)
        if isinstance(raw.get("_request_provenance"), dict):
            attributes["request_provenance"] = raw["_request_provenance"]
        if parsed.raw_response or not attributes["item_type"] or not str(attributes.get("description") or "").strip():
            raise ValueError("vision response failed schema validation")
        return AnalysisResult(
            task=task,
            image_sha256=image_sha256,
            latency_ms=(perf_counter() - started) * 1000.0,
            attributes=attributes,
        )
    except Exception as error:  # every item is isolated; the batch continues
        return AnalysisResult(
            task=task,
            image_sha256=image_sha256,
            latency_ms=(perf_counter() - started) * 1000.0,
            error_code=type(error).__name__,
            error_message=str(error),
        )


def _normalized_color(value: str) -> str:
    normalized = (value or "").strip().lower().replace("_", "-").replace(" ", "-")
    aliases = {
        "grey": "gray",
        "dark-blue": "navy",
        "light-grey": "gray",
        "off-white": "cream",
        "ivory": "cream",
        "khaki": "tan",
    }
    return aliases.get(normalized, normalized)


def _catalog_color_labels(value: str) -> set[str]:
    """Map free-form/multi-color source labels to comparable color tokens."""
    text = re.sub(r"[_/,;+&-]+", " ", (value or "").strip().lower())
    phrases = {
        "light blue": "light-blue",
        "dark blue": "navy",
        "off white": "cream",
        "blush": "pink",
        "rose": "pink",
        "mint": "green",
        "maroon": "burgundy",
        "grey": "gray",
        "ivory": "cream",
        "khaki": "tan",
    }
    labels = {canonical for phrase, canonical in phrases.items() if phrase in text}
    palette = {
        "black", "white", "gray", "navy", "blue", "red", "burgundy", "pink",
        "green", "olive", "yellow", "orange", "purple", "brown", "tan", "beige",
        "cream", "gold", "silver",
    }
    words = set(text.split())
    labels.update(palette & words)
    return {_normalized_color(label) for label in labels}


def _quality_metrics(results: list[AnalysisResult]) -> dict[str, Any]:
    successful = [result for result in results if result.attributes is not None]
    latencies = [result.latency_ms for result in successful]
    type_rows = [
        result
        for result in successful
        if result.task.item_type and result.task.item_type not in {"other", "unknown"}
    ]
    color_rows = [
        result
        for result in successful
        if _normalized_color(result.task.color) not in {"", "unknown", "n/a", "none"}
    ]
    type_exact_matches = sum(
        result.attributes["item_type"] == result.task.item_type for result in type_rows
    )
    type_slot_matches = sum(
        infer_slot(result.attributes["item_type"]) == infer_slot(result.task.item_type)
        for result in type_rows
    )
    color_matches = sum(
        _normalized_color(result.attributes["primary_color"])
        in _catalog_color_labels(result.task.color)
        for result in color_rows
    )
    confidences = [float(result.attributes.get("confidence") or 0.0) for result in successful]
    return {
        "type_label_count": len(type_rows),
        "type_exact_accuracy": (
            round(type_exact_matches / len(type_rows), 4) if type_rows else None
        ),
        "type_slot_accuracy": (
            round(type_slot_matches / len(type_rows), 4) if type_rows else None
        ),
        "color_label_count": len(color_rows),
        "color_accuracy": round(color_matches / len(color_rows), 4) if color_rows else None,
        "mean_confidence": round(statistics.fmean(confidences), 4) if confidences else None,
        "latency_ms_mean": round(statistics.fmean(latencies), 2) if latencies else None,
        "latency_ms_p50": round(statistics.median(latencies), 2) if latencies else None,
        "latency_ms_max": round(max(latencies), 2) if latencies else None,
    }


def enrich_catalog(
    *,
    database_dsn: str,
    client: VisionClient,
    model: str,
    tasks: list[CatalogVisionTask],
    workers: int = 2,
    force: bool = False,
    progress_every: int = 10,
) -> dict[str, Any]:
    if not 1 <= workers <= 8:
        raise ValueError("workers must be between 1 and 8")
    initialize_database(database_dsn)
    prompt = build_analysis_prompt()
    prompt_version = _prompt_version(prompt)
    connection = connect(database_dsn)
    results: list[AnalysisResult] = []
    skipped = 0
    read_failures = 0
    started_at = perf_counter()

    def persist(result: AnalysisResult) -> None:
        nonlocal read_failures
        if result.attributes is not None:
            complete_analysis(
                connection,
                item_id=result.task.item_id,
                attributes=result.attributes,
                model=model,
                prompt_version=_prompt_version(prompt + target_data(result.task.item_type,
                                                                      result.task.source_name,
                                                                      result.task.source_description)),
                image_sha256=result.image_sha256,
                latency_ms=result.latency_ms,
            )
        else:
            fail_analysis(
                connection,
                item_id=result.task.item_id,
                error_code=result.error_code,
                error_message=result.error_message,
                latency_ms=result.latency_ms,
            )
            if result.error_code in {"FileNotFoundError", "OSError", "ValueError"}:
                read_failures += 1
        connection.commit()
        results.append(result)
        processed = len(results)
        if progress_every and processed % progress_every == 0:
            succeeded = sum(item.attributes is not None for item in results)
            print(
                f"catalog_vision_progress={processed}/{len(tasks)} "
                f"succeeded={succeeded} failed={len(results) - succeeded} "
                f"skipped={skipped}",
                flush=True,
            )

    pending: set[Future[AnalysisResult]] = set()
    try:
        with ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="catalog-vision"
        ) as executor:
            for task in tasks:
                task_prompt_version = _prompt_version(prompt + target_data(task.item_type,
                                                                           task.source_name,
                                                                           task.source_description))
                try:
                    image_bytes, image_sha256 = _read_image(task)
                except (OSError, ValueError) as error:
                    begin_analysis(
                        connection,
                        item_id=task.item_id,
                        image_sha256="",
                        model=model,
                        prompt_version=task_prompt_version,
                    )
                    connection.commit()
                    persist(
                        AnalysisResult(
                            task=task,
                            image_sha256="",
                            latency_ms=0.0,
                            error_code=type(error).__name__,
                            error_message=str(error),
                        )
                    )
                    continue
                if not force and analysis_is_current(
                    connection,
                    item_id=task.item_id,
                    image_sha256=image_sha256,
                    model=model,
                    prompt_version=task_prompt_version,
                ):
                    skipped += 1
                    stored = get_analysis(connection, task.item_id)
                    cached_attributes = None
                    if stored is not None:
                        try:
                            decoded = json.loads(stored["attributes_json"] or "{}")
                            if isinstance(decoded, dict):
                                cached_attributes = decoded
                        except (TypeError, json.JSONDecodeError):
                            pass
                    results.append(
                        AnalysisResult(
                            task=task,
                            image_sha256=image_sha256,
                            latency_ms=float(stored["latency_ms"] or 0.0) if stored else 0.0,
                            attributes=cached_attributes,
                            cached=True,
                        )
                    )
                    continue
                begin_analysis(
                    connection,
                    item_id=task.item_id,
                    image_sha256=image_sha256,
                    model=model,
                    prompt_version=task_prompt_version,
                )
                connection.commit()
                pending.add(
                    executor.submit(
                        _analyze, client, prompt, task, image_bytes, image_sha256
                    )
                )
                if len(pending) >= workers * 2:
                    finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in finished:
                        persist(future.result())
            while pending:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    persist(future.result())

        attempted_results = [result for result in results if not result.cached]
        succeeded = sum(result.attributes is not None for result in attempted_results)
        available = sum(result.attributes is not None for result in results)
        report = {
            "schema_version": "styleforge.catalog-vision-run.v1",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "configuration": {
                "model": model,
                "prompt_version": prompt_version,
                "workers": workers,
                "force": force,
            },
            "counts": {
                "selected": len(tasks),
                "attempted": len(attempted_results),
                "completed": succeeded,
                "failed": len(attempted_results) - succeeded,
                "skipped_current": skipped,
                "available_results": available,
                "image_read_failures": read_failures,
            },
            "quality_against_existing_labels": _quality_metrics(results),
            "wall_time_seconds": round(perf_counter() - started_at, 3),
            "database_status": analysis_counts(connection),
            "items": [
                {
                    "item_id": result.task.item_id,
                    "source": result.task.source,
                    "catalog_type": result.task.item_type,
                    "catalog_color": result.task.color,
                    "status": (
                        "cached"
                        if result.cached
                        else ("completed" if result.attributes is not None else "failed")
                    ),
                    "latency_ms": round(result.latency_ms, 2),
                    "attributes": result.attributes,
                    "error_code": result.error_code,
                    "error_message": result.error_message,
                }
                for result in results
            ],
        }
        return report
    finally:
        connection.close()


def build_parser() -> argparse.ArgumentParser:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default=settings.database_dsn)
    parser.add_argument("--source")
    parser.add_argument("--item-id", action="append", default=[])
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--known-labels-only",
        action="store_true",
        help="select only items with existing type and color labels for evaluation",
    )
    parser.add_argument(
        "--stratified",
        action="store_true",
        help="round-robin the limited sample across catalog item types",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument(
        "--report",
        type=Path,
        default=settings.artifact_root / "evaluation" / "catalog_vision_run.json",
    )
    return parser


def main() -> None:
    configure_utf8_console()
    args = build_parser().parse_args()
    if not args.database:
        raise SystemExit("STYLEFORGE_DATABASE_DSN or --database is required")
    settings = Settings.from_env()
    initialize_database(args.database)
    tasks = load_tasks(
        args.database,
        source=args.source,
        item_ids=tuple(args.item_id),
        limit=args.limit,
        known_labels_only=args.known_labels_only,
        stratified=args.stratified,
    )
    if args.dry_run:
        print(f"catalog_vision_selected={len(tasks)} dry_run=true")
        for task in tasks[:20]:
            print(f"{task.item_id}\t{task.source}\t{task.absolute_path}")
        return
    client = vision_client_from_settings(settings)
    if client is None:
        raise SystemExit("Vision analysis is disabled by STYLEFORGE_VISION_ENABLED")
    report = enrich_catalog(
        database_dsn=args.database,
        client=client,
        model=settings.vision_model,
        tasks=tasks,
        workers=args.workers,
        force=args.force,
        progress_every=args.progress_every,
    )
    write_json_atomic(args.report.resolve(), report)
    print(f"catalog_vision_report={args.report.resolve()}")
    print(f"catalog_vision_counts={report['counts']}")
    print(f"catalog_vision_quality={report['quality_against_existing_labels']}")


if __name__ == "__main__":
    main()
