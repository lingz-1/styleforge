"""Direct item retrieval. The caller supplies only the authenticated wardrobe."""

import re
from styleforge.orchestration.item_lookup import Lookup
from styleforge.services.wardrobe_retrieval import keyword_retrieve_wardrobe

TYPES = {
    "shoes": {"shoes", "footwear"},
    "pants": {"pants", "jeans", "trousers"},
    "dress": {"dress"},
    "shorts": {"shorts"},
    "skirt": {"skirt"},
    "jacket": {"outwear", "outerwear", "jacket", "coat"},
    "bag": {"bag", "handbag"},
    "top": {"top", "shirt", "sweater"},
}
ALIAS = {
    "footwear": "shoes",
    "trousers": "pants",
    "outerwear": "jacket",
    "coat": "jacket",
    "tops": "top",
    "handbag": "bag",
}
UNKNOWN = {"", "unknown", "none", "n/a", "未知", "unspecified"}
SCENE_HINTS = {
    "commute": "office business casual workwear",
    "work": "office workwear",
    "ceremony": "formal occasion",
    "date": "date night outfit",
    "sport": "athletic workout",
    "travel": "travel luggage carry on",
}


def phrase(f):
    value = norm(f.value)
    if f.field == "occasion":
        return SCENE_HINTS.get(value, value)
    return value


def norm(x):
    return str(x or "").lower().replace("-", " ").replace("_", " ").strip()


def fact(item, facet):
    profile = getattr(item, "lookup_profile", None)
    if profile is not None:
        from styleforge.services.lookup_attributes import assess

        state = assess(profile, facet)
        return None if state == "unknown" else (state == "matched") != facet.exclude
    attrs = getattr(item, "attributes", {}) or {}
    key = facet.field
    value = norm(facet.value)
    raw = attrs.get(key)
    if key == "color":
        raw = attrs.get("primary_color") or item.color
        if getattr(item, "color_conflict", False):
            return None
    values = {norm(s) for s in (raw if isinstance(raw, list) else [raw])} - UNKNOWN
    synonyms = {
        "commute": {"work", "business"},
        "sport": {"sports"},
        "date": {"date night"},
        "loose": {"oversized", "relaxed"},
        "slim": {"fitted", "skinny"},
        "long sleeve": {"long", "full length"},
    }
    if values:
        if values & ({value, norm(facet.source)} | synonyms.get(value, set())):
            return True
        if key == "season" and "all season" in values:
            return True
        if key in {"color", "material", "pattern", "sleeve_length"}:
            return False
    text = norm(" ".join([item.name, item.description, *item.features]))
    if re.search(r"(?<![a-z])" + re.escape(value) + r"(?![a-z])", text):
        return True
    return None


def lookup_items(spec, items, retriever, connection, limit=10):
    category = ALIAS.get(norm(spec.category), norm(spec.category))
    allowed = TYPES.get(category)
    pool = [i for i in items if not allowed or i.item_type in allowed]
    by_id = {i.item_id: i for i in pool}
    facts = {i.item_id: [fact(i, f) for f in spec.facets] for i in pool}
    pool = [
        i
        for i in pool
        if not any(
            flag is not None and flag == f.exclude for flag, f in zip(facts[i.item_id], spec.facets)
        )
    ]
    if not pool:
        return [], {"reason": "no_eligible_items", "pool": 0}
    terms = [phrase(f) for f in spec.facets if not f.exclude]
    query = " ".join(dict.fromkeys([*terms, category]))
    facets = spec.facets
    probes = []
    if retriever is None:
        base = keyword_retrieve_wardrobe(query, pool, limit=len(pool))
    elif facets and callable(getattr(type(retriever), "search_facets", None)):
        base, probes = retriever.search_facets(
            query, [f"{phrase(f)} {category}" for f in facets], pool, connection=connection,
        )
    else:
        base = retriever.search(query, pool, connection=connection, limit=len(pool))
    # Score the scoped wardrobe before truncation so excluded items cannot starve recall.
    cap = 50
    raw = (
        base.item_ids if base.semantic_available else list(facts.keys() & {i.item_id for i in pool})
    )
    if base.semantic_available and facets and not probes:
        queries = [f"{phrase(f)} {category}" for f in facets]
        probes = retriever.search_many(
            queries, [pool] * len(queries), connection=connection, limit=len(pool)
        )
    colors = {}
    if base.semantic_available and any(f.field == "color" for f in facets):
        colors = retriever.infer_item_colors(
            pool, connection=connection, min_margin=0.0
        ).predictions
    ranked = []
    credible = set()
    for uid in raw:
        if uid not in by_id:
            continue
        signals = []
        supported = True
        for j, (f, flag) in enumerate(zip(facets, facts[uid])):
            if flag is not None:
                signals.append(1.0)
            elif probes and probes[j].semantic_available and uid in probes[j].final_scores:
                s = probes[j].final_scores[uid]
                if f.field == "color" and uid in colors:
                    prediction = colors[uid]
                    matched = prediction.color == norm(f.value)
                    if f.exclude and matched and prediction.margin >= 0.015:
                        signals.append(0.0)
                        continue
                    if not f.exclude and not matched:
                        supported = False
                    s = 0.7 * s + 0.3 * float(matched)
                t = 1 - s if f.exclude else s
                if f.field not in {"season", "occasion", "style"} and t < 0.5:
                    supported = False
                signals.append(t)
            else:
                signals.append(0.0)
        base_score = base.final_scores.get(uid, 0.0)
        if signals:
            # A weak facet should not disappear behind a high aggregate score.
            weakest = min(signals)
            if weakest <= 0 or any(f.exclude and s < 0.35 for f, s in zip(facets, signals)):
                continue
            weight = 0.28 if any(f.exclude for f in facets) else (0.8 if len(facets) > 1 else 0.38)
            score = weight * base_score + (1 - weight) * (
                0.6 * sum(signals) / len(signals) + 0.4 * weakest
            )
            if supported:
                credible.add(uid)
        else:
            score = base_score
        ranked.append((score, uid))
    ranked.sort(key=lambda x: (-x[0], x[1]))
    ranked = ranked[:cap]
    if len(facets) >= 3 and not any(uid in credible for _, uid in ranked):
        ranked = []
    return [uid for _, uid in ranked[:limit]], {
        "pool": len(pool),
        "recalled": len(raw),
        "kept": len(ranked),
        "mode": base.mode,
        "encoding": (getattr(base, "diagnostics", None) or {}).get("encoding", {}),
        "reason": "candidates" if ranked else "insufficient_evidence",
    }


def lookup_types(spec):
    category = ALIAS.get(norm(spec.category), norm(spec.category))
    return TYPES.get(category, {category})


def grouped_lookup(spec, items, retriever, connection, limit=10, profiles=None):
    from styleforge.services.lookup_attributes import assess, snapshot

    allowed = lookup_types(spec)
    pool = [i for i in items if norm(i.item_type) in allowed]
    ranked, info = lookup_items(spec, pool, retriever, connection, limit=50)
    order = {uid: j for j, uid in enumerate(ranked)}
    exact, similar = [], []
    for item in pool:
        uid = item.item_id
        profile = profiles[uid] if profiles is not None else snapshot(item)
        details = []
        for f in spec.facets:
            details.append(
                {
                    "condition": ("排除" if f.exclude else "") + f.source,
                    "field": f.field,
                    "state": assess(profile, f),
                    **profile.get(f.field, {}),
                }
            )
        if any(f.exclude and d["state"] == "different" for f, d in zip(spec.facets, details)):
            continue
        card = {"item_id": uid, "name": item.name, "color": item.color, "conditions": details}
        hits = sum(d["state"] == "matched" for d in details)
        uncertain_match = any(
            not f.exclude
            and d["state"] == "unknown"
            and any(
                norm(f.value) in e["values"] or norm(f.source) in e["values"]
                for e in d.get("evidence", [])
            )
            for f, d in zip(spec.facets, details)
        )
        if hits == len(details):
            exact.append(card)
        elif (
            uid in order
            or (uncertain_match and hits >= len(details) - 1)
            or hits
            and hits >= len(details) - 1
            and any(not f.exclude and d["state"] == "matched" for f, d in zip(spec.facets, details))
        ):
            similar.append(card)
    exact.sort(key=lambda x: order.get(x["item_id"], len(order)))
    similar.sort(
        key=lambda x: (
            x["item_id"] not in order,
            -sum(d["state"] == "matched" for d in x["conditions"])
            if x["item_id"] not in order
            else 0,
            order.get(x["item_id"], len(order)),
        )
    )
    info.update(
        exact_count=len(exact),
        similar_count=len(similar),
        reason="exact" if exact else "similar_only" if similar else "insufficient_evidence",
    )
    cap = min(limit, 50)
    return exact[:cap], similar[:cap], info


def execute_lookup(workflow, task, route):
    from styleforge.repositories.database import database_session
    from styleforge.repositories.wardrobe_repository import list_items

    parsed = route.extracted.get("lookup")
    with database_session(workflow.database_path) as conn:
        if parsed is not None:
            spec = Lookup.model_validate(parsed)
            items = list_items(conn, task.user_id, item_types=lookup_types(spec))
            exact, similar, info = grouped_lookup(spec, items, workflow.wardrobe_retriever, conn)
        else:
            items = list_items(conn, task.user_id)
            raw = route.extracted["subject"]
            result = (
                workflow.wardrobe_retriever.search(raw, items, connection=conn, limit=10)
                if workflow.wardrobe_retriever
                else keyword_retrieve_wardrobe(raw, items, limit=10)
            )
            ids, info = result.item_ids, {"reason": "original_query", "mode": result.mode}
            index = {i.item_id: i for i in items}
            exact = []
            similar = [
                {
                    "item_id": uid,
                    "name": index[uid].name,
                    "color": index[uid].color,
                    "conditions": [],
                }
                for uid in ids
            ]
    message = f"按商品属性找到 {len(exact)} 件精确匹配。" if exact else "未找到可确认的精确匹配。"
    if similar:
        message += f"另列出 {len(similar)} 件相似单品，请核对差异或待确认条件。"
    return {
        "status": "completed",
        "result": {
            "summary": message,
            "items": exact,
            "exact_items": exact,
            "similar_items": similar,
            "retrieval": info,
        },
    }
