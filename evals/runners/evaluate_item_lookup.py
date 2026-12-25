"""Replay frozen queries with the same wardrobe and reference labels."""

import csv
import json
import statistics
import os
import numpy as np
from evals.runners.evaluate_complex_wardrobe import (
    prepare,
    OUT,
    ITEMS,
    VISION,
    IDS,
    metrics,
    matches,
    KS,
)
from styleforge.repositories.database import database_session
from styleforge.services.item_lookup import lookup_items
from styleforge.orchestration.item_lookup import build_lookup, Lookup

DEST = OUT / "optimized"


def write(name, rows):
    with (DEST / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(c):
    items, embed, r = prepare(c)
    queries = json.loads((OUT / "rankings.json").read_text(encoding="utf8"))
    specs = {
        s["zh"]: s
        for s in map(json.loads, (DEST / "rewrites.jsonl").read_text(encoding="utf8").splitlines())
    }
    details = []
    rows = []
    for q in queries:
        subject = q["zh"]
        spec = specs[subject]
        build_lookup(subject, spec["lookup"])
        rank, info = lookup_items(
            Lookup.model_validate(spec["lookup"]), items, r, c, limit=len(items)
        )
        raw = r.search(spec["query"], items, connection=c, limit=len(items)).item_ids
        gold = set(q["truth"])
        cat, *conds = q["conditions"].split()
        checks = {i: [matches(VISION[i]["attributes"], t) for t in conds] for i in IDS}
        assert gold == {i for i, x in zip(IDS, ITEMS) if x["item_type"] == cat and all(checks[i])}
        details.append(dict(zh=subject, truth=sorted(gold), new=rank, raw=raw, info=info))
        if not gold:
            print("zero", subject, len(rank), info)
            continue
        for mode, ids in [
            ("baseline", q["rankings"]["llm_mix"]),
            ("rewrite", raw),
            ("optimized", rank),
        ]:
            assert set(ids) <= set(IDS)
            m = metrics(ids, gold)
            for k in KS:
                m["Attr" + str(k)] = float(np.mean([checks[i] for i in ids[:k]])) if ids else 0.0
            rows.append(
                dict(
                    group=q["group"],
                    zh=subject,
                    mode=mode,
                    n=len(gold),
                    conditions=len(conds) + 1,
                    returned=len(ids),
                    **m,
                )
            )
    write("per_query.csv", rows)
    (DEST / "rankings.json").write_text(json.dumps(details, ensure_ascii=False), encoding="utf8")
    summary = []
    for g in ["ALL", "3+", *dict.fromkeys(t["group"] for t in rows)]:
        for mode in ["baseline", "rewrite", "optimized"]:
            part = [
                t
                for t in rows
                if t["mode"] == mode
                and (g == "ALL" or t["group"] == g or g == "3+" and t["conditions"] >= 3)
            ]
            entry = dict(
                group=g,
                mode=mode,
                count=len(part),
                **{k: statistics.mean(t[k] for t in part) for k in m},
            )
            summary.append(entry)
            print(
                g,
                mode,
                *[round(entry[k], 4) for k in ["P10", "R10", "Hit10", "MRR", "N10", "Strict1"]],
            )
    write("summary.csv", summary)


if __name__ == "__main__":
    with database_session(os.environ["STYLEFORGE_TEST_DATABASE_DSN"]) as conn:
        main(conn)
