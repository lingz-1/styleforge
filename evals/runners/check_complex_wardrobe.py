"""Independent check of ranking metrics and query-paired uncertainty."""

import csv
import json
import math
from pathlib import Path
import numpy as np

root = Path("artifacts/evaluation/complex_wardrobe")
ranks = json.loads((root / "rankings.json").read_text("utf8"))
rows = {
    (r["zh"], r["method"]): r
    for r in csv.DictReader((root / "per_query.csv").open(encoding="utf-8-sig"))
}
assert len(ranks) == 66 and len(rows) == 590
for q in ranks:
    gold = set(q["truth"])
    if not gold:
        print(q["zh"], "no annotated hit; returned", len(q["rankings"]["llm_mix"]))
        continue
    for method, rank in q["rankings"].items():
        row = rows[q["zh"], method]
        pos = [j for j, i in enumerate(rank, 1) if i in gold]

        def check(key, value):
            assert math.isclose(float(row[key]), value, abs_tol=1e-10), (key, value)

        check("MRR", 1 / pos[0] if pos else 0)
        check("Strict1", int(1 in pos))
        for k in [5, 10, 20, 50]:
            selected = [p for p in pos if p <= k]
            check(f"P{k}", len(selected) / k)
            check(f"R{k}", len(selected) / len(gold))
            check(f"Hit{k}", int(bool(selected)))
            def dcg(positions):
                return sum(1 / math.log2(p + 1) for p in positions)
            check(f"N{k}", dcg(selected) / dcg(range(1, min(k, len(gold)) + 1)))
rng = np.random.default_rng(42)
for a, b in [("llm_mix", "zh_mix"), ("llm_mix", "llm_vec"), ("llm_only", "zh_mix")]:
    delta = np.array(
        [
            float(rows[q["zh"], a]["P10"]) - float(rows[q["zh"], b]["P10"])
            for q in ranks
            if q["truth"]
        ]
    )
    print(
        a,
        b,
        "delta, CI, wins/ties/losses",
        delta.mean(),
        np.quantile(rng.choice(delta, (10000, len(delta))).mean(axis=1), [0.025, 0.975]),
        sum(delta > 0),
        sum(delta == 0),
        sum(delta < 0),
    )
for method in ["llm_mix", "zh_mix", "llm_only"]:
    group = [r for (q, m), r in rows.items() if m == method and len(r["conditions"].split()) >= 3]
    print(
        "3+",
        method,
        len(group),
        [
            round(np.mean([float(r[k]) for r in group]), 4)
            for k in ("P10", "R10", "Hit10", "N10", "MRR", "Strict1")
        ],
    )
for r in ranks:
    if r["group"] == "否定":
        print(
            r["zh"],
            r["llm"],
            len(r["truth"]),
            len(set(r["rankings"]["llm_mix"][:10]) & set(r["truth"])),
        )
print("Verified", len(rows), "rankings")
