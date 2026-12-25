"""Replay frozen parses against eight isolated, real PostgreSQL wardrobes."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from threading import Barrier
from time import perf_counter
from uuid import uuid4

import numpy as np
import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from evals.runners.encode_complex_wardrobe import IDS, ITEMS, OUT
from styleforge.core.schemas import CatalogItem, ImageStatus
from styleforge.integrations.embeddings.text_embedder import TextEmbedder
from styleforge.orchestration.item_lookup import Lookup
from styleforge.repositories.catalog_repository import upsert_items
from styleforge.repositories.database import database_session, initialize_database
from styleforge.repositories.business_pool import database_pool, pool_snapshot
from styleforge.repositories.personal_embedding_repository import upsert_personal_embedding
from styleforge.repositories.wardrobe_repository import add_items, list_items
from styleforge.services.item_lookup import grouped_lookup, lookup_types, norm
from styleforge.services.wardrobe_retrieval import WardrobeHybridRetriever


DEST = OUT.parent / "wardrobe_concurrency_v25"
USERS = [f"wardrobe{n:02d}" for n in range(8)]
OWNED = {user: {f"{user}-{i}" for i in IDS} for user in USERS}
INPUTS = [
    OUT / "vectors.npz",
    OUT / "rankings.json",
    OUT / "optimized" / "rewrites.jsonl",
    Path("evals/fixtures/public_wardrobe.json"),
]
MODEL_DIR = Path("artifacts/models")



@contextmanager
def isolated_schema():
    config = os.getenv("STYLEFORGE_TEST_DATABASE_DSN") or os.getenv("STYLEFORGE_DATABASE_DSN")
    if not config:
        raise ValueError("Set STYLEFORGE_TEST_DATABASE_DSN to the local test database")
    params = conninfo_to_dict(config)
    target = {"host": "127.0.0.1", "port": "56482", "dbname": "postgres"}
    if any(params.get(k) != v for k, v in target.items()) or "service" in params:
        raise ValueError("Only the 127.0.0.1:56482/postgres test instance is allowed")
    # Do not inherit search paths, alternate server addresses or connection options.
    auth = {key: params[key] for key in ("user", "password") if key in params}
    base = make_conninfo(**auth, **target, hostaddr=target["host"], options="")
    schema = "wardrobe_bench_" + uuid4().hex
    dsn = make_conninfo(base, options=f"-csearch_path={schema}")
    identifier = sql.Identifier(schema)
    with psycopg.connect(base, autocommit=True) as control:
        control.execute(sql.SQL("CREATE SCHEMA {}").format(identifier))
        try:
            with database_session(dsn) as c:
                if c.execute("SELECT current_schema()").fetchone()[0] != schema:
                    raise RuntimeError("Benchmark schema isolation failed")
            initialize_database(dsn)
            yield dsn
        finally:
            control.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(identifier))


def load_workload():
    with np.load(INPUTS[0], allow_pickle=False) as data:
        vectors = data["vectors"]
        if (
            list(data["ids"]) != IDS or len(set(IDS)) != 582
            or vectors.shape != (582, 512)
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
        ):
            raise ValueError("Invalid wardrobe vectors or ID order")
    parses = {
        row["zh"]: row["lookup"]
        for row in map(json.loads, INPUTS[2].read_text("utf8").splitlines())
    }
    workload = json.loads(INPUTS[1].read_text("utf8"))
    for row in workload:
        row["lookup"] = parses[row["zh"]]
        Lookup.model_validate(row["lookup"])
        if not set(row["truth"]).issubset(IDS):
            raise ValueError("Unknown label in rankings")
    return vectors, workload


def seed(dsn, vectors):
    fields = (
        "source", "gender", "item_type", "main_category", "name", "color", "description",
        "features", "image_filename", "relative_image_path",
    )
    with database_session(dsn) as c:
        for user in USERS:
            ids = [f"{user}-{i}" for i in IDS]
            items = [
                CatalogItem(
                    item_id=key,
                    image_status=ImageStatus.AVAILABLE,
                    **{k: item[k] for k in fields},
                )
                for key, item in zip(ids, ITEMS, strict=True)
            ]
            upsert_items(c, items, "wardrobe-concurrency-v24")
            add_items(c, user, ids)
            c.executemany(
                "INSERT INTO personal_wardrobe_items(item_id,user_id,ownership_status,"
                "review_status,created_at,updated_at) VALUES (%s,%s,'owned','confirmed',now(),now())",
                [(key, user) for key in ids],
            )
            for key, vector in zip(ids, vectors, strict=True):
                upsert_personal_embedding(
                    c, item_id=key, vector=vector, embedding_kind="image", model_revision="fashionclip"
                )
        c.execute("ANALYZE catalog_items")
        c.execute("ANALYZE wardrobe_items")
        c.execute("ANALYZE personal_item_embeddings")


def request(dsn, retriever, index, query, level, gate=None):
    user = USERS[index % len(USERS)]
    gold = {f"{user}-{item}" for item in query["truth"]}
    row = dict(
        index=index, concurrency=level, user=user, zh=query["zh"], group=query["group"],
        truth=sorted(gold), error=None, cross_user_ids=[], hit10=None, exact_hit10=None,
    )
    encoding = {}
    if gate:
        gate.wait(timeout=60)
    started = perf_counter()
    try:
        with database_session(dsn) as c:
            connected = perf_counter()
            spec = Lookup.model_validate(query["lookup"])
            allowed = lookup_types(spec)
            items = list_items(c, user, item_types=allowed)
            loaded = perf_counter()
            exact, similar, info = grouped_lookup(
                spec, items, retriever, c, limit=10
            )
            ranked = perf_counter()
            encoding = info.get("encoding") or {}
        elapsed = perf_counter() - started
        a, b = ([card["item_id"] for card in group] for group in (exact, similar))
        loaded_ids = {item.item_id for item in items}
        foreign = (loaded_ids | set(a + b)) - OWNED[user]
        row.update(
            connect_ms=(connected - started) * 1000,
            list_ms=(loaded - connected) * 1000,
            lookup_ms=(ranked - loaded) * 1000,
            exact=a, similar=b, mode=info.get("mode", "no_eligible_items"),
            cross_user_ids=sorted(foreign), item_count=len(items),
        )
        expected = {
            f"{user}-{key}" for key, item in zip(IDS, ITEMS, strict=True)
            if norm(item["item_type"]) in allowed
        }
        if foreign or loaded_ids != expected or len(items) != len(expected) or not set(a + b) <= expected:
            row["error"] = "wardrobe_scope_mismatch"
        elif len(set(a + b)) != len(a + b):
            row["error"] = "duplicate_result"
        elif info.get("mode") not in {"semantic", "hybrid"} or not encoding.get("batch_size"):
            row["error"] = "no_semantic_retrieval"
        if gold:
            row["hit10"] = bool(gold.intersection((a + b)[:10]))
            row["exact_hit10"] = bool(gold.intersection(a[:10]))
    except Exception as exc:
        elapsed = perf_counter() - started
        row["error"] = type(exc).__name__
    row.update(
        latency_ms=elapsed * 1000, encoded=int(bool(encoding)),
        model_ms=encoding.get("model_ms", 0), batch_size=encoding.get("batch_size", 0),
        wait_ms=encoding.get("wait_ms", 0),
    )
    return row


def summarize(rows, seconds):
    valid = [r for r in rows if r["error"] is None]
    labeled = [r for r in rows if r["truth"]]
    summary = dict(
        concurrency=rows[0]["concurrency"], users=len({r["user"] for r in rows}),
        requests=len(rows), valid=len(valid), errors=len(rows) - len(valid),
        cross_user_requests=sum(bool(r["cross_user_ids"]) for r in rows),
        encoded_requests=sum(bool(r["encoded"]) for r in rows),
        wall_seconds=seconds, requests_per_second=len(rows) / seconds,
        valid_per_second=len(valid) / seconds, labeled=len(labeled),
    )
    for field in ("hit10", "exact_hit10"):
        hits = sum(bool(r[field]) and r["error"] is None for r in labeled)
        summary[field] = hits / len(labeled) if labeled else None
    selected = sum(len(r["exact"][:10]) for r in valid)
    matches = sum(len(set(r["exact"][:10]).intersection(r["truth"])) for r in valid)
    summary.update(
        exact_returned=selected, exact_correct=matches,
        exact_micro_precision=matches / selected if selected else None,
        exact_p10=matches / (10 * len(labeled)) if labeled else None,
        empty_truth_with_exact=sum(bool(r["exact"]) for r in valid if not r["truth"]),
        batched_requests=sum(r["batch_size"] > 1 for r in valid),
    )
    for key in ("latency_ms", "connect_ms", "list_ms", "lookup_ms", "model_ms", "wait_ms"):
        values = [row[key] for row in valid]
        for p in (50, 95):
            summary[f"{key}_p{p}"] = float(np.percentile(values, p)) if values else None
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args()
    dest = args.output
    if args.rounds <= 0:
        parser.error("--rounds must be positive")
    vectors, queries = load_workload()
    report = dict(
        utc=datetime.now(timezone.utc).isoformat(), items_per_user=len(IDS), users=len(USERS),
        rounds=args.rounds, queries=len(queries), model="FashionCLIP CPU float32",
        inputs={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in INPUTS},
        latency_scope="acquire + category-scoped list_items + grouped_lookup + release, valid requests only",
        hit10_scope="exact then similar, frozen proxy labels, errors count as misses",
        threads={k: os.getenv(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        levels=[],
    )
    retriever = WardrobeHybridRetriever(
        embedding_dir=OUT, model_dir=MODEL_DIR,
        text_embedder=TextEmbedder(MODEL_DIR, device="cpu", precision="float32"),
        catalog_store_factory=lambda: None,
    )
    dest.mkdir(parents=True, exist_ok=True)
    with isolated_schema() as dsn, database_pool(dsn):
        seed(dsn, vectors)
        warmup = request(dsn, retriever, 0, queries[0], 1)
        if warmup["error"]:
            raise RuntimeError(f"Warmup failed: {warmup['error']}")
        with (dest / "samples.jsonl").open("w", encoding="utf8") as output:
            for level in (1, 4, 8):
                gate = Barrier(level)
                with ThreadPoolExecutor(max_workers=level) as pool:
                    started = perf_counter()
                    futures = [
                        pool.submit(request, dsn, retriever, i, q, level, gate if i < level else None)
                        for i, q in enumerate(queries * args.rounds)
                    ]
                    rows = [f.result() for f in futures]
                    elapsed = perf_counter() - started
                summary = summarize(rows, elapsed)
                report["levels"].append(summary)
                print(json.dumps(summary), flush=True)
                for row in rows:
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
        report["database_pool"] = pool_snapshot(dsn)
    (dest / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf8")
    if any(level["errors"] for level in report["levels"]):
        raise SystemExit("Benchmark recorded invalid requests; see samples.jsonl")


if __name__ == "__main__":
    main()
