"""Replay fixed parses with separate exact and similar rankings."""

import csv
from dataclasses import replace
import json
import os
import statistics
from collections import Counter
from styleforge.services.item_lookup import grouped_lookup
from styleforge.services.lookup_attributes import snapshot
from styleforge.orchestration.item_lookup import Lookup
from styleforge.repositories.database import database_session
from evals.runners.evaluate_complex_wardrobe import prepare, OUT, metrics, KS, VISION, matches

dest = OUT.parent / "wardrobe_groups_v25"


def write(name, rows):
    with (dest / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(c):
    dest.mkdir(exist_ok=True)
    items, _, r = prepare(c)
    profiles = {i.item_id: snapshot(i) for i in items}
    # Production applies profile evidence at both admission and exact classification.
    items = [replace(i, lookup_profile=profiles[i.item_id]) for i in items]
    (dest / "attributes.json").write_text(json.dumps(profiles, ensure_ascii=False), encoding="utf8")
    print(
        len(profiles),
        sum(bool(v) for v in profiles.values()),
        Counter(k for v in profiles.values() for k in v),
    )
    old = OUT / "optimized"
    specs = {
        s["zh"]: s["lookup"]
        for s in map(json.loads, (old / "rewrites.jsonl").read_text("utf8").splitlines())
    }
    baseline = {s["zh"]: s["new"] for s in json.loads((old / "rankings.json").read_text("utf8"))}
    rows = []
    details = []
    for q in json.loads((OUT / "rankings.json").read_text("utf8")):
        z = q["zh"]
        spec = Lookup.model_validate(specs[z])
        exact, similar, info = grouped_lookup(spec, items, r, c, 50, profiles)
        a, b = ([x["item_id"] for x in group] for group in (exact, similar))
        assert len(set(a + b)) == len(a + b)
        gold = set(q["truth"])
        details.append(
            dict(
                zh=z,
                group=q["group"],
                truth=sorted(gold),
                exact=a,
                similar=b,
                previous=baseline[z],
                info=info,
            )
        )
        if not gold:
            print(z, len(a), len(b))
            continue
        conds = q["conditions"].split()[1:]
        for mode, ids in [
            ("previous", baseline[z]),
            ("exact", a),
            ("similar", b),
            ("combined", (a + b)[:50]),
        ]:
            m = metrics(ids, gold)
            for k in KS:
                m["Attr" + str(k)] = (
                    statistics.mean(
                        matches(VISION[i]["attributes"], t) for i in ids[:k] for t in conds
                    )
                    if ids
                    else 0
                )
            rows.append(
                dict(
                    zh=z,
                    group=q["group"],
                    mode=mode,
                    n=len(gold),
                    returned=len(ids),
                    conditions=len(conds) + 1,
                    **m,
                )
            )
    assert len(details) == 66
    (dest / "rankings.json").write_text(json.dumps(details, ensure_ascii=False), encoding="utf8")
    write("per_query.csv", rows)
    summary = []
    for g in ["ALL", "3+", *dict.fromkeys(t["group"] for t in rows)]:
        for mode in ["previous", "exact", "similar", "combined"]:
            part = [
                t
                for t in rows
                if t["mode"] == mode
                and (g == "ALL" or t["group"] == g or g == "3+" and t["conditions"] >= 3)
            ]
            out = dict(
                group=g,
                mode=mode,
                count=len(part),
                **{k: statistics.mean(t[k] for t in part) for k in m},
            )
            summary.append(out)
            if g == "ALL":
                print(
                    mode,
                    *[round(out[k], 4) for k in ["P10", "R10", "Hit10", "MRR", "N10", "Strict1"]],
                )
    write("summary.csv", summary)


if __name__ == "__main__":
    with database_session(os.environ["STYLEFORGE_TEST_DATABASE_DSN"]) as conn:
        main(conn)
