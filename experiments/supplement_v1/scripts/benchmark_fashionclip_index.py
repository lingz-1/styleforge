"""Benchmark the rebuilt 126,928 x 512 FashionCLIP IndexFlatIP.

This measures FAISS index search only: text/image encoding, HTTP, database
filtering and reranking are outside this latency scope. The index is rebuilt
locally because the original full-size index binary was not present.
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/evaluation/supplement_v1/fashionclip_full_rebuild"
TOP_K = 10
SEED = 20261216


def pct(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def main() -> None:
    faiss.omp_set_num_threads(1)
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "completed":
        raise RuntimeError("index manifest is not completed")
    load_started = time.perf_counter()
    index = faiss.read_index(str(OUT / "fashionclip.index"))
    load_ms = (time.perf_counter() - load_started) * 1000
    vectors = np.load(OUT / "embeddings.npy", mmap_mode="r")
    ids = np.load(OUT / "item_ids.npy")
    assert index.ntotal == len(ids) == 126928
    assert index.d == 512
    assert index.metric_type == faiss.METRIC_INNER_PRODUCT
    assert vectors.shape == (126928, 512)
    rng = np.random.default_rng(SEED)
    query_ids = rng.choice(len(ids), size=1200, replace=False)
    queries = np.ascontiguousarray(vectors[query_ids], dtype=np.float32)
    # Verify search works and scores are inner products of normalized vectors.
    sample_d, sample_i = index.search(queries[:1], TOP_K)
    assert sample_i.shape == (1, TOP_K) and len(set(sample_i[0].tolist())) == TOP_K
    self_scores = [float(index.search(queries[i:i+1], 1)[0][0][0]) for i in range(3)]
    assert all(0.999 <= s <= 1.001 for s in self_scores)

    # Warm up (also avoids reporting allocator/cache warm-up as steady state).
    for _ in range(20):
        index.search(queries[:1], TOP_K)

    per_query_ms: list[float] = []
    for i in range(600):
        q = np.ascontiguousarray(queries[i:i+1])
        started = time.perf_counter()
        index.search(q, TOP_K)
        per_query_ms.append((time.perf_counter() - started) * 1000)

    batches = {}
    for batch, iterations in ((10, 40), (32, 20), (100, 10)):
        timings = []
        for _ in range(iterations):
            q = np.ascontiguousarray(queries[600:600 + batch])
            started = time.perf_counter()
            index.search(q, TOP_K)
            timings.append((time.perf_counter() - started) * 1000)
        batches[str(batch)] = {
            "iterations": iterations,
            "batch_ms_mean": statistics.mean(timings),
            "per_query_ms_mean": statistics.mean(timings) / batch,
            "per_query_ms_p95_of_batches": pct(timings, 95) / batch,
        }
    report = {
        "schema_version": "supplement_faiss_latency_v1",
        "status": "completed",
        "scope": "IndexFlatIP.search CPU, threads=1, top_k=10; excludes FashionCLIP encoding/API/DB/reranking",
        "index": str((OUT / "fashionclip.index").relative_to(ROOT)).replace("\\", "/"),
        "index_ntotal": index.ntotal,
        "index_dimension": index.d,
        "index_type": manifest["index_type"],
        "metric": manifest["metric"],
        "top_k": TOP_K,
        "queries": "1200 deterministic unit vectors sampled from the embedding matrix; first 600 single-query measured",
        "faiss_omp_threads": 1,
        "index_load_ms": load_ms,
        "single_query_ms": {
            "n": len(per_query_ms),
            "mean": statistics.mean(per_query_ms),
            "p50": pct(per_query_ms, 50),
            "p95": pct(per_query_ms, 95),
            "p99": pct(per_query_ms, 99),
            "max": max(per_query_ms),
            "min": min(per_query_ms),
        },
        "batch_search": batches,
        "self_top1_scores": self_scores,
        "encode_build_seconds": manifest["encode_build_seconds"],
        "index_build_seconds": manifest["index_build_seconds"],
        "index_bytes": manifest["index_bytes"],
        "note": "Rebuilt local index; not the unavailable original production index. Index-only latency, so it is a floor rather than end-to-end retrieval latency.",
    }
    path = ROOT / "artifacts/evaluation/supplement_v1/faiss_latency.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
