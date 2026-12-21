"""Frozen second draw of catalogs and preferences from the same item pool."""

from choice_probe import choices, score, SYSTEM, OUT, main

ARMS = ("base", "focus", "matched", "frontier_full", "frontier")


def held():
    yield from choices(8192, ARMS)


if __name__ == "__main__":
    main(held, ARMS, OUT.parent / "choice_v26", SYSTEM, score)
