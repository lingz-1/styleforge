"""Bounded attribute-based MMR for wardrobe retrieval and outfit planning."""
from __future__ import annotations

import re
from typing import Any

from styleforge.core.categories import infer_slot
from styleforge.services.wardrobe_scope import garment_group
from styleforge.agentic.event_guidance import COLORS


MAIN = {"top", "bottom", "one_piece"}
NEUTRALS = {"black", "white", "gray", "grey", "navy", "beige", "cream", "brown"}
SHAPES = re.compile(r"\b(?:a-line|straight|oversized|fitted|wide-leg|slim|relaxed|mini|midi|maxi|cropped|pleated|flared)\b")


def color_of(item):
    color = (getattr(item, "color", "") or "").strip().casefold()
    if getattr(item, "color_conflict", False) or color in {"unknown", "未知", "unspecified"}:
        return ""
    return COLORS.get(color, color)


def _profile(item):
    text = " ".join([getattr(item, "name", "") or "", *(getattr(item, "features", ()) or ())]).casefold()
    return garment_group(item), color_of(item), frozenset(SHAPES.findall(text))


def _overlap(left, right):
    return len(left & right) / max(1, len(left | right))


def _similarity(left, right):
    family, color, shape = left
    other, hue, cut = right
    return (0.35 * (family == other) + 0.4 * bool(color and color == hue)
            + 0.25 * _overlap(shape, cut))


def rank_slot(pool, capacity, reserved, visible, event, penalties=None):
    """Fuse the similarity, occasion and neutral shortlists before truncation."""
    if capacity <= 0:
        return []
    excluded = {i.item_id for i in visible}
    pool = [i for i in pool if i.item_id not in excluded]
    if not pool:
        return []
    lookup = {i.item_id: i for i in pool}
    ranks = {i.item_id: event.rank(i) for i in pool}
    width = max(6, capacity * 3)
    channels = [pool[:width]]
    if event.black_tie:
        formal = [i for i in pool if ranks[i.item_id][1]]
        channels.append(sorted(formal, key=lambda i: -ranks[i.item_id][1])[:width])
    for color in event.colors:
        channels.append([i for i in pool if color_of(i) == color][:width])
    if event.colors or event.avoid:
        channels.append([i for i in pool if color_of(i) in NEUTRALS - set(event.colors)][:width])
    relevance: dict[str, float] = {}
    for channel in channels:
        for index, item in enumerate(channel):
            uid = item.item_id
            relevance[uid] = max(relevance.get(uid, 0.0), 1 / (1 + index / 8))
    chosen = [lookup[i] for i in dict.fromkeys(reserved) if i in lookup][:capacity]
    candidates = [lookup[k] for k in relevance if k not in reserved]
    profiles = {i.item_id: _profile(i) for i in [*visible, *chosen, *candidates]}
    # Limit theme dominance while preserving a full pool when no alternatives exist.
    theme_limit = (capacity + len(visible) + 1) // 2
    while candidates and len(chosen) < capacity:
        previous = [*visible, *chosen]
        counts = [color_of(i) for i in previous]
        theme_count = sum(c in event.colors for c in counts)

        def score(item):
            uid = item.item_id
            allowed, formal, theme = ranks[uid]
            color = profiles[uid][1]
            similarity = max((_similarity(profiles[uid], profiles[i.item_id]) for i in previous), default=0)
            bonus = (0.4 if color not in counts else 0.15) if theme else 0.0
            value = 0.68 * relevance[uid] - 0.32 * similarity + bonus
            return allowed, formal, not (theme and theme_count >= theme_limit), value - (penalties or {}).get(uid, 0)

        best = max(candidates, key=score)
        chosen.append(best)
        candidates.remove(best)
    return chosen


def clothing_profile(items, fixed=()):
    main = [i for i in items if infer_slot(i.item_type) in MAIN and i.item_id not in fixed]
    return (frozenset(i.item_id for i in main),
            frozenset(color_of(i) for i in main if color_of(i)),
            frozenset((i.item_type, shape) for i in main for shape in (_profile(i)[2] or {""})))


def clothing_similarity(a, b):
    if not a[0] or not b[0]:
        return 0.0
    if a[0] == b[0]:
        return 1.0
    shared = 2 * len(a[0] & b[0]) / (len(a[0]) + len(b[0]))
    return 0.65 * shared + 0.15 * _overlap(a[1], b[1]) + 0.20 * _overlap(a[2], b[2])


def plan_cores(cores: list[list[Any]], target: int, fixed=()):
    """Keep the best shoe per clothing combination, then diversify strong cores."""
    distinct = {}
    for core in cores:
        ids = frozenset(i.item_id for i in core if infer_slot(i.item_type) in MAIN)
        distinct.setdefault(ids, core)
        if len(distinct) >= 24:
            break
    ranked = [(idx, core, clothing_profile(core, fixed)) for idx, core in enumerate(distinct.values())]
    selected = []
    while ranked and len(selected) < target:
        def score(row):
            similarity = max((clothing_similarity(row[2], prev[2]) for prev in selected), default=0)
            return 0.65 / (1 + row[0] / 12) - 0.35 * similarity
        best = max(ranked, key=score)
        ranked.remove(best)
        selected.append(best)
    return [row[1] for row in selected]
