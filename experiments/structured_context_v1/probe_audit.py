"""Offline applicability and coverage audit. No API calls."""

from collections import Counter
from revision_pairs import cases
from choice_probe import choices
from choice_holdout import held


def main():
    freq = Counter()
    coverage = Counter()
    for uid, s, _ in cases():
        freq[uid] += 1
        if freq[uid] != (2 if uid in {"SC-WX-017", "SC-WX-015"} else 1):
            continue
        coverage["tasks"] += 1
        groups = s["batch_context_product_evidence"]["groups"]
        filters = s["batch_generation_contexts"][1]["revision_retrieval"].get(
            "evidence_filters", []
        )
        for idx, t in enumerate(s["batch_revision_context"]["targets"], 1):
            for r in t["replacements"]:
                slot = r["slot"]
                coverage[slot] += 1
                coverage["suggestions"] += bool(r["candidate_item_ids"])
                coverage["same_slot_group"] += any(
                    g["slot"] == slot and g["item_ids"] for g in groups
                )
                matching = [f for f in filters if f["slot"] == slot and f["target_index"] == idx]
                coverage["filter_record"] += bool(matching)
                coverage["product_goals"] += any(
                    f["required_product_goal_count"] > 0 for f in matching
                )
                coverage["reduced"] += any(
                    f["candidate_count_before"] > f["qualified_count"] for f in matching
                )
    print(coverage)
    original = {q for _, arm, _, p in choices() if arm == "base" for q in p.splitlines()[:3]}
    counts = Counter()
    for n, arm, gold, p in held():
        if arm != "frontier":
            continue
        lines = p.splitlines()
        for goal, (best, legal, _) in zip(lines[:3], gold):
            cards = [
                line.split(" | ")[0]
                for line in lines[3:]
                if line.split(" | ")[1] == goal.split("，")[0]
            ]
            assert best in cards and set(cards) <= set(legal)
            counts["retained"] += len(cards)
            counts["eligible"] += len(legal)
            counts["duplicate_goals"] += goal in original
            counts["single"] += len(cards) == 1
            counts["decisions"] += 1
    print(counts)


if __name__ == "__main__":
    main()
