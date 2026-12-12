"""Evaluate StyleForge FashionCLIP on a reproducible full-gallery CIR task."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
APPS_API_ROOT = WORKSPACE_ROOT / "apps" / "api"
if str(APPS_API_ROOT) not in sys.path:
    sys.path.insert(0, str(APPS_API_ROOT))

from evals.polyvore_benchmark import (  # noqa: E402
    PRIMARY_VARIANTS,
    PolyvoreDataset,
    evaluate_full_gallery_cir,
    sample_fitb_cases,
)
from evals.runners.evaluate_polyvore_baselines import (  # noqa: E402
    DEFAULT_CACHE,
    DEFAULT_DATASET_ROOT,
    DEFAULT_MODEL_DIR,
    SQLiteEmbeddingCache,
    _ensure_fashionclip_embeddings,
    _model_revision,
    _source_manifest,
    _workspace_output,
)
from styleforge.common.console import configure_utf8_console  # noqa: E402
from styleforge.common.files import write_json_atomic  # noqa: E402
from styleforge.vision.fashion_clip import shared_fashion_clip_encoder  # noqa: E402


DEFAULT_REPORT = (
    WORKSPACE_ROOT / "artifacts" / "evaluation" / "v2" / "styleforge_polyvore_cir.json"
)


def run_evaluation(
    *,
    dataset_root: Path,
    report_path: Path,
    cache_path: Path,
    model_dir: Path,
    variant: str,
    split: str,
    seed: int,
    max_cases: int | None,
    device: str,
    precision: str,
    embedding_batch_size: int,
    image_workers: int,
    query_batch_size: int,
) -> dict[str, Any]:
    if variant not in PRIMARY_VARIANTS:
        raise ValueError(f"CIR requires one of {sorted(PRIMARY_VARIANTS)}")
    report_path = _workspace_output(report_path)
    cache_path = _workspace_output(cache_path)
    started = time.perf_counter()
    dataset = PolyvoreDataset(dataset_root, variant)
    raw_cases = dataset.load_fitb(split, require_items=False)
    chosen_cases = sample_fitb_cases(raw_cases, max_cases, seed=seed)
    cases = dataset.resolve_fitb_cases(split, chosen_cases)
    gallery = dataset.load_gallery_items(split)
    items = {item.embedding_key: item for item in gallery}
    for case in cases:
        for item in (*case.question_items, *case.answer_items):
            items.setdefault(item.embedding_key, item)

    model_dir = Path(model_dir).expanduser().resolve()
    model_revision = _model_revision(model_dir)
    encoder = shared_fashion_clip_encoder(
        model_dir,
        device=device,
        precision=precision,
    )
    cache = SQLiteEmbeddingCache(
        cache_path,
        model_revision=model_revision,
        dimension=encoder.dimension,
    )
    try:
        embeddings, encoding = _ensure_fashionclip_embeddings(
            items,
            encoder=encoder,
            cache=cache,
            batch_size=embedding_batch_size,
            image_workers=image_workers,
        )
    finally:
        cache.close()
    metrics = evaluate_full_gallery_cir(
        cases,
        gallery,
        embeddings,
        ks=(10, 30, 50),
        query_batch_size=query_batch_size,
    )
    report = {
        "schema_version": "styleforge.polyvore-full-gallery-cir.v1",
        "status": "complete",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "name": "official-fitb-derived-full-category-gallery",
            "query": "official FITB incomplete outfit",
            "relevant_item": "the single official FITB correct answer",
            "gallery": "all unique items in the same split and semantic category",
            "context_items_excluded": True,
            "published_csa_net_protocol_equivalent": False,
        },
        "configuration": {
            "dataset_root": str(Path(dataset_root).expanduser().resolve()),
            "dataset_access": "read_only",
            "workspace_output": str(report_path),
            "variant": variant,
            "split": split,
            "seed": seed,
            "max_cases": max_cases,
            "model_dir": str(model_dir),
            "model_revision": model_revision,
            "device": device,
            "precision": precision,
            "embedding_batch_size": embedding_batch_size,
            "image_workers": image_workers,
            "query_batch_size": query_batch_size,
            "cache_path": str(cache_path),
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "source_counts": {
            "fitb": len(raw_cases),
            "evaluated_queries": len(cases),
            "gallery_items": len(gallery),
        },
        "mapping_audit": dataset.audit_references(split, (), raw_cases),
        "source_files": _source_manifest(dataset, (split,)),
        "encoding": encoding,
        "metrics": metrics,
        "elapsed_seconds": time.perf_counter() - started,
        "limitations": [
            "CSA-Net's official modified CIR annotations/code were not publicly released; "
            "these retrieval metrics must not be mixed with a differently constructed gallery."
        ],
    }
    write_json_atomic(report_path, report)
    return report


def _positive_limit(value: int) -> int | None:
    return value if value > 0 else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--variant", choices=sorted(PRIMARY_VARIANTS), default="disjoint")
    parser.add_argument("--split", choices=("valid", "test"), default="test")
    parser.add_argument("--seed", type=int, default=20260916)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--precision",
        choices=("float32", "float16", "bfloat16"),
        default="float16",
    )
    parser.add_argument("--embedding-batch-size", type=int, default=512)
    parser.add_argument("--image-workers", type=int, default=16)
    parser.add_argument("--query-batch-size", type=int, default=256)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    configure_utf8_console()
    args = build_parser().parse_args(argv)
    for name in ("embedding_batch_size", "image_workers", "query_batch_size"):
        if getattr(args, name) < 1:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive")
    report = run_evaluation(
        dataset_root=args.dataset_root,
        report_path=args.report,
        cache_path=args.cache,
        model_dir=args.model_dir,
        variant=args.variant,
        split=args.split,
        seed=args.seed,
        max_cases=_positive_limit(args.max_cases),
        device=args.device,
        precision=args.precision,
        embedding_batch_size=args.embedding_batch_size,
        image_workers=args.image_workers,
        query_batch_size=args.query_batch_size,
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "report": str(Path(args.report).expanduser().resolve()),
                "elapsed_seconds": report["elapsed_seconds"],
                "metrics": report["metrics"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
