"""Analyze real P-Outfit images and build a resumable visual-attribute cache."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
API_ROOT = WORKSPACE_ROOT / "apps" / "api"
for value in (WORKSPACE_ROOT, API_ROOT):
    if str(value) not in sys.path:
        sys.path.insert(0, str(value))

from evals.p_outfit_vision import SCHEMA_VERSION  # noqa: E402
from evals.wardrobe_fixtures import (  # noqa: E402
    DEFAULT_P_OUTFIT_CASES_PATH,
    _raw_p_outfit_color,
    load_fixture,
)
from styleforge.common.console import configure_utf8_console  # noqa: E402
from styleforge.common.files import write_json_atomic  # noqa: E402
from styleforge.core.config import Settings  # noqa: E402
from styleforge.pipelines.enrich_catalog_vision import (  # noqa: E402
    AnalysisResult,
    CatalogVisionTask,
    _analyze,
    _prompt_version,
    _quality_metrics,
    _read_image,
    _stratified_sample,
    target_hash,
)
from styleforge.vision.clothing_analysis import build_analysis_prompt  # noqa: E402
from styleforge.vision.vision_client import vision_client_from_settings  # noqa: E402


DEFAULT_CACHE = (
    WORKSPACE_ROOT / "artifacts" / "evaluation" / "v3" / "p_outfit_vision_attributes.json"
)
DEFAULT_IMAGE_ROOT = Path(r"E:\01-style-dataset\p-outfit\images")


def _fixture_tasks(fixture_name: str, image_root: Path) -> list[CatalogVisionTask]:
    root = image_root.resolve()
    tasks: list[CatalogVisionTask] = []
    for item in load_fixture(fixture_name).items:
        if item.source != "polyvore":
            continue
        dataset_item_id = str(item.dataset_item_id or "").strip()
        if not dataset_item_id:
            continue
        relative_path = str(item.relative_image_path or "").strip()
        if not relative_path:
            relative_path = f"nondisjoint/train/{dataset_item_id}.jpg"
        path = (root / relative_path).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Image escapes P-Outfit root: {dataset_item_id}")
        tasks.append(
            CatalogVisionTask(
                item_id=dataset_item_id,
                source="p_outfit",
                item_type=item.item_type,
                color=item.color,
                source_name=item.name,
                source_description=item.description,
                relative_path=relative_path.replace("\\", "/"),
                absolute_path=path,
            )
        )
    return tasks


def load_tasks(cases_path: Path, image_root: Path) -> list[CatalogVisionTask]:
    payload = json.loads(cases_path.read_text(encoding="utf-8"))
    schema_version = payload.get("schema_version")
    if schema_version == "styleforge.wardrobe-quality-benchmark.v2":
        fixture_names = {
            str(case.get("fixture") or "").strip()
            for case in payload.get("cases") or []
            if str(case.get("fixture") or "").strip()
        }
        if not fixture_names:
            raise ValueError("Current P-Outfit benchmark does not reference a fixture")
        by_id = {
            task.item_id: task
            for fixture_name in sorted(fixture_names)
            for task in _fixture_tasks(fixture_name, image_root)
        }
        return sorted(by_id.values(), key=lambda task: (task.item_type, task.item_id))
    if schema_version != "styleforge.p-outfit-cases.v1":
        raise ValueError("Unsupported P-Outfit cases schema")
    root = image_root.resolve()
    by_id: dict[str, CatalogVisionTask] = {}
    for case in payload.get("cases") or []:
        for item in case.get("items") or []:
            dataset_item_id = str(item.get("item_id") or "").strip()
            if not dataset_item_id or dataset_item_id in by_id:
                continue
            path = (root / "nondisjoint" / "train" / f"{dataset_item_id}.jpg").resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"Image escapes P-Outfit root: {dataset_item_id}")
            by_id[dataset_item_id] = CatalogVisionTask(
                item_id=dataset_item_id,
                source="p_outfit",
                item_type=str(item.get("item_type") or "").strip(),
                color=_raw_p_outfit_color(item),
                source_name=str(item.get("title") or item.get("url_name") or ""),
                source_description=str(item.get("description") or ""),
                relative_path=f"nondisjoint/train/{dataset_item_id}.jpg",
                absolute_path=path,
            )
    return sorted(by_id.values(), key=lambda task: (task.item_type, task.item_id))


def _empty_cache(model: str, prompt_version: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "prompt_version": prompt_version,
        "items": {},
        "summary": {},
    }


def _load_cache(path: Path, model: str, prompt_version: str) -> dict[str, Any]:
    if not path.is_file():
        return _empty_cache(model, prompt_version)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported P-Outfit visual cache schema")
    if not isinstance(payload.get("items"), dict):
        raise ValueError("P-Outfit visual cache items must be an object")
    return payload


def enrich(
    *,
    tasks: list[CatalogVisionTask],
    cache_path: Path,
    client: Any,
    model: str,
    force: bool = False,
    progress_every: int = 10,
    workers: int = 1,
    max_provider_failures: int = 0,
) -> dict[str, Any]:
    if not 1 <= workers <= 8 or len({task.item_id for task in tasks}) != len(tasks):
        raise ValueError("Use 1..8 workers and unique item IDs")
    prompt = build_analysis_prompt()
    prompt_version = _prompt_version(prompt)
    cache = _load_cache(cache_path, model, prompt_version)
    cache_items: dict[str, dict[str, Any]] = cache["items"]
    results: list[AnalysisResult] = []
    attempted = 0
    skipped = 0
    started = perf_counter()
    provider_failures = 0

    def analyze(task: CatalogVisionTask) -> AnalysisResult:
        item_started = perf_counter()
        try:
            image_bytes, image_sha256 = _read_image(task)
        except (OSError, ValueError) as error:
            return AnalysisResult(
                task=task,
                image_sha256="",
                latency_ms=(perf_counter() - item_started) * 1000.0,
                error_code=type(error).__name__,
                error_message=str(error),
            )
        else:
            current = cache_items.get(task.item_id)
            if (
                not force
                and isinstance(current, dict)
                and current.get("status") == "completed"
                and current.get("image_sha256") == image_sha256
                and current.get("model") == model
                and current.get("prompt_version") == prompt_version
                and current.get("target_sha256") == target_hash(task.item_type, task.source_name, task.source_description)
                and isinstance(current.get("attributes"), dict)
                and str(current["attributes"].get("description") or "").strip()
            ):
                return AnalysisResult(
                    task=task,
                    image_sha256=image_sha256,
                    latency_ms=float(current.get("latency_ms") or 0.0),
                    attributes=current["attributes"],
                    cached=True,
                )
            return _analyze(client, prompt, task, image_bytes, image_sha256)

    def analyze_all():
        # Only this main thread persists checkpoints; workers perform API reads.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            iterator = iter(tasks)
            pending = {pool.submit(analyze, task) for task in [next(iterator, None) for _ in range(workers)]
                       if task is not None}
            try:
                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        yield future.result()
                        task = next(iterator, None)
                        if task is not None:
                            pending.add(pool.submit(analyze, task))
            finally:
                for future in pending:
                    future.cancel()

    for result in analyze_all():
        task = result.task
        if result.cached:
            skipped += 1
            results.append(result)
            continue
        attempted += bool(result.image_sha256)

        previous = cache_items.get(task.item_id)
        previous_attempts = (
            int(previous.get("attempt_count") or 0) if isinstance(previous, dict) else 0
        )
        now = datetime.now(timezone.utc).isoformat()
        cache_items[task.item_id] = {
            "status": "completed" if result.attributes is not None else "failed",
            "item_type": task.item_type,
            "source_color": task.color,
            "relative_image_path": task.relative_path,
            "image_sha256": result.image_sha256,
            "model": model,
            "prompt_version": prompt_version,
            "target_sha256": target_hash(task.item_type, task.source_name, task.source_description),
            "attributes": result.attributes or {},
            "confidence": (
                float(result.attributes.get("confidence") or 0.0)
                if result.attributes is not None
                else 0.0
            ),
            "attempt_count": previous_attempts + 1,
            "latency_ms": round(result.latency_ms, 2),
            "error_code": result.error_code,
            "error_message": result.error_message[:1000],
            "analyzed_at": now if result.attributes is not None else "",
            "updated_at": now,
        }
        results.append(result)
        cache["updated_at"] = now
        cache["model"] = model
        cache["prompt_version"] = prompt_version
        write_json_atomic(cache_path, cache)
        provider_failures = provider_failures + 1 if result.error_code == "VisionUnavailable" else 0
        if max_provider_failures and provider_failures >= max_provider_failures:
            raise RuntimeError(f"Vision provider failed {provider_failures} consecutive items; checkpoint saved")
        if progress_every and len(results) % progress_every == 0:
            succeeded = sum(value.attributes is not None for value in results)
            print(
                f"p_outfit_vision_progress={len(results)}/{len(tasks)} "
                f"available={succeeded} failed={len(results) - succeeded} "
                f"cached={skipped}",
                flush=True,
            )

    succeeded = sum(result.attributes is not None for result in results)
    summary = {
        "selected": len(tasks),
        "workers": workers,
        "attempted": attempted,
        "completed": sum(
            result.attributes is not None and not result.cached for result in results
        ),
        "failed": sum(result.attributes is None for result in results),
        "skipped_current": skipped,
        "available_results": succeeded,
        "wall_time_seconds": round(perf_counter() - started, 3),
        "quality_against_source_labels": _quality_metrics(results),
    }
    cache["updated_at"] = datetime.now(timezone.utc).isoformat()
    cache["summary"] = summary
    write_json_atomic(cache_path, cache)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_P_OUTFIT_CASES_PATH)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--item-id", action="append", default=[])
    parser.add_argument(
        "--fixture",
        action="append",
        default=[],
        help="select all P-Outfit image items used by one or more wardrobe fixtures",
    )
    parser.add_argument("--stratified", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    parser.add_argument(
        "--max-provider-failures",
        type=int,
        default=3,
        help="stop after this many consecutive provider failures; 0 disables the guard",
    )
    return parser


def main() -> None:
    configure_utf8_console()
    args = build_parser().parse_args()
    settings = Settings.from_env()
    tasks = load_tasks(args.cases.resolve(), args.image_root.resolve())
    if args.fixture:
        fixture_ids = {
            str(item.dataset_item_id)
            for fixture_name in args.fixture
            for item in load_fixture(fixture_name).items
            if item.source == "polyvore"
        }
        tasks = [task for task in tasks if task.item_id in fixture_ids]
    if args.item_id:
        selected = set(args.item_id)
        tasks = [task for task in tasks if task.item_id in selected]
    if args.limit is not None:
        if args.limit < 1:
            raise SystemExit("--limit must be positive")
        tasks = (
            _stratified_sample(tasks, args.limit)
            if args.stratified
            else tasks[: args.limit]
        )
    if args.dry_run:
        available = sum(task.absolute_path.is_file() for task in tasks)
        print(f"p_outfit_vision_selected={len(tasks)} images_available={available}")
        return
    client = vision_client_from_settings(settings)
    if client is None:
        raise SystemExit("Vision analysis is disabled by STYLEFORGE_VISION_ENABLED")
    summary = enrich(
        tasks=tasks,
        cache_path=args.cache.resolve(),
        client=client,
        model=settings.vision_model,
        force=args.force,
        progress_every=args.progress_every,
        workers=args.workers,
        max_provider_failures=args.max_provider_failures,
    )
    print(f"p_outfit_vision_cache={args.cache.resolve()}")
    print(f"p_outfit_vision_summary={summary}")


if __name__ == "__main__":
    main()
