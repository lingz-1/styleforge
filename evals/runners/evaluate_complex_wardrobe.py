"""Measure single-wardrobe retrieval against frozen visual proxy labels."""

import csv
import json
import os
from pathlib import Path
import numpy as np
from evals.runners.encode_complex_wardrobe import OUT, IDS, ITEMS, VISION
from styleforge.core.schemas import CatalogItem, ImageStatus
from styleforge.integrations.embeddings.text_embedder import TextEmbedder
from styleforge.services.wardrobe_retrieval import (
    WardrobeHybridRetriever,
    keyword_retrieve_wardrobe,
    _expanded_query,
)
from styleforge.repositories.database import database_session
from styleforge.repositories.personal_embedding_repository import (
    PersonalEmbeddingStore,
    upsert_personal_embedding,
)

KS = (5, 10, 20, 50)


def matches(attr, cond):
    key, values = cond.split("=")
    value = attr.get(key.rstrip("!"))
    labels = set(value if isinstance(value, list) else [value]) - {None, "", "unknown", "none"}
    if key == "season" and "all-season" in labels:
        labels.update(["summer", "winter", "spring", "fall"])
    return bool(labels) and (bool(labels.intersection(values.split("|"))) != key.endswith("!"))


def metrics(rank, truth):
    assert len(set(rank)) == len(rank)
    hit = np.array([int(i in truth) for i in rank])
    out = {}
    for k in KS:
        rel = hit[:k]
        weights = 1 / np.log2(np.arange(2, k + 2))
        count = int(rel.sum())
        out.update(
            {
                f"P{k}": count / k,
                f"R{k}": count / len(truth),
                f"N{k}": float(rel @ weights[: len(rel)] / weights[: min(k, len(truth))].sum()),
                f"Hit{k}": int(count > 0),
                f"Ceiling{k}": min(k, len(truth)) / k,
                f"Strict{k}": count / len(rel) if len(rel) else 0,
            }
        )
    out["MRR"] = 1 / (int(np.argmax(hit)) + 1) if hit.any() else 0
    out["Strict1"] = int(hit[0]) if len(hit) else 0
    return out


def write(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def prepare(c):
    data = np.load(OUT / "vectors.npz")
    assert list(data["ids"]) == IDS and len(set(IDS)) == 582
    assert data["vectors"].shape == (582, 512) and np.allclose(
        np.linalg.norm(data["vectors"], axis=1), 1, atol=1e-5
    )
    c.execute("CREATE TEMP TABLE catalog_items (item_id text primary key, embedding_status text)")
    c.execute(
        "CREATE TEMP TABLE personal_item_embeddings (item_id text primary key, embedding_kind text,dimension int, vector_blob bytea,model_revision text,input_fingerprint text,embedded_at text)"
    )
    items = []
    for i, x, v in zip(IDS, ITEMS, data["vectors"]):
        assert VISION[i]["status"] == "completed"
        c.execute("INSERT INTO pg_temp.catalog_items VALUES (%s,'pending')", (i,))
        upsert_personal_embedding(
            c, item_id=i, vector=v, embedding_kind="image", model_revision="fashionclip"
        )
        items.append(
            CatalogItem(
                item_id=i,
                image_status=ImageStatus.AVAILABLE,
                **{
                    k: x[k]
                    for k in [
                        "source",
                        "gender",
                        "item_type",
                        "main_category",
                        "name",
                        "color",
                        "description",
                        "features",
                        "image_filename",
                        "relative_image_path",
                    ]
                },
            )
        )
    embed = TextEmbedder(Path("artifacts/models"), device="cpu", precision="float32")
    retriever = WardrobeHybridRetriever(
        embedding_dir=OUT,
        model_dir=Path("artifacts/models"),
        text_embedder=embed,
        catalog_store_factory=lambda: None,
    )
    return items, embed, retriever


def run(c):
    items, embed, retriever = prepare(c)
    store = PersonalEmbeddingStore(c)
    queries = list(
        csv.DictReader(
            open("evals/fixtures/complex_retrieval.tsv", encoding="utf8"), delimiter="\t"
        )
    )
    rewrites = {
        r["zh"]: r
        for r in map(json.loads, (OUT / "rewrites.jsonl").read_text(encoding="utf8").splitlines())
    }
    assert len(rewrites) == len(queries)
    rows = []
    details = []
    for q in queries:
        category, *conds = q["conditions"].split()
        checks = {
            i: [x.item_type == category] + [matches(VISION[i]["attributes"], t) for t in conds]
            for i, x in zip(IDS, items)
        }
        truth = {i for i, b in checks.items() if all(b)}
        ranks = {}
        q["llm"] = rewrites[q["zh"]]["query"] or q["zh"]
        for lang in ["zh", "en", "llm"]:
            query = q[lang]
            result = retriever.search(query, items, connection=c, limit=len(items))
            assert result.semantic_available and result.diagnostics["semantic_scored"] == len(
                result.item_ids
            ), (q, result.diagnostics)
            ranks[lang + "_mix"] = result.item_ids
            ranks[lang + "_kw"] = keyword_retrieve_wardrobe(query, items, limit=len(items)).item_ids
            text = "a fashion item " + _expanded_query(query.lower())[0]
            scores = store.score_items(embed.embed_texts([text])[0], result.item_ids)
            ranks[lang + "_vec"] = sorted(scores, key=lambda i: (-scores[i], i))
        ranks["llm_only"] = ranks["llm_mix"] if rewrites[q["zh"]]["query"] else []
        details.append({**q, "truth": sorted(truth), "rankings": ranks})
        for method, rank in ranks.items():
            if not truth:
                continue
            detail = metrics(rank, truth)
            for k in KS:
                detail["Attr" + str(k)] = (
                    float(np.mean([checks[i][1:] for i in rank[:k]])) if rank else 0
                )
            rows.append(
                {**q, "method": method, "relevant": len(truth), "returned": len(rank), **detail}
            )
    (OUT / "rankings.json").write_text(json.dumps(details, ensure_ascii=False), encoding="utf8")
    write("per_query.csv", rows)
    groups = ["ALL"] + list(dict.fromkeys(r["group"] for r in rows))
    summary = []
    for group in groups:
        for method in ranks:
            part = [
                r for r in rows if r["method"] == method and (group == "ALL" or r["group"] == group)
            ]
            summary.append(
                dict(
                    group=group,
                    method=method,
                    n=len(part),
                    **{k: np.mean([r[k] for r in part]) for k in ["relevant", "returned", *detail]},
                )
            )
    write("summary.csv", summary)
    print("empty", [d["zh"] for d in details if not d["truth"]])
    for r in summary:
        if r["group"] == "ALL" or r["method"] == "zh_mix":
            print(
                r["group"],
                r["method"],
                r["n"],
                *[
                    round(r[k], 4)
                    for k in ("P10", "R10", "N10", "Hit10", "MRR", "Strict1", "Attr10")
                ],
            )


if __name__ == "__main__":
    with database_session(os.environ["STYLEFORGE_TEST_DATABASE_DSN"]) as conn:
        run(conn)
