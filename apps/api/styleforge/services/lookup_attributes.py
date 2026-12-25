"""Build a query-independent attribute snapshot without changing the source catalog."""

import re

VOCAB = {
    "color": "black white brown gray blue red purple green pink orange beige cream yellow navy gold silver tan ivory burgundy khaki taupe teal turquoise violet coral maroon lavender olive",
    "material": "leather suede canvas knit cotton denim wool silk linen chiffon velvet polyester satin nylon lace cashmere",
    "pattern": "striped floral plaid solid dotted printed leopard",
    "fit": "loose slim regular straight",
    "sleeve_length": "long_sleeve short_sleeve sleeveless",
    "subtype": "clutch backpack tote sneakers boots sandals pumps heels flats loafers coat blouse t_shirt shirt cardigan hoodie blazer jeans travel_bag",
    "season": "winter summer spring fall",
    "occasion": "travel party outdoor sport commute ceremony wedding",
}
ALIASES = {
    "t_shirt": "tee tshirt T恤",
    "black": "黑色",
    "white": "白色",
    "brown": "棕色",
    "gray": "grey 灰色",
    "red": "红色",
    "blue": "蓝色",
    "green": "绿色",
    "pink": "粉色",
    "purple": "紫色",
    "leather": "皮革 真皮",
    "silk": "真丝",
    "canvas": "帆布",
    "suede": "麂皮",
    "cotton": "纯棉",
    "denim": "牛仔布",
    "knit": "knitted 针织",
    "wool": "羊毛",
    "striped": "stripes stripe pinstripe pinstriped 条纹",
    "floral": "碎花",
    "solid": "纯色",
    "plaid": "checked 格纹",
    "loose": "oversized relaxed 宽松",
    "slim": "skinny fitted 修身 紧身",
    "long_sleeve": "long_sleeved 长袖",
    "short_sleeve": "short_sleeved 短袖",
    "sleeveless": "无袖",
    "clutch": "手拿包",
    "sneakers": "sneaker trainers 运动鞋",
    "boots": "boot 靴子",
    "summer": "夏季",
    "winter": "冬季",
    "sport": "sports athletic 运动",
    "commute": "通勤",
    "travel": "旅行",
}


def norm(x):
    return str(x or "").lower().replace("-", " ").replace("_", " ").strip()


def values(raw):
    seq = raw if isinstance(raw, (list, tuple, set)) else [raw]
    return {norm(v) for v in seq if isinstance(v, str)} - {
        "",
        "unknown",
        "none",
        "n/a",
        "未知",
        "unspecified",
        "其他",
        "other",
    }


WORDS = {
    k: {norm(alias): norm(v) for v in group.split() for alias in [v, *ALIASES.get(v, "").split()]}
    for k, group in VOCAB.items()
}
PATTERNS = {
    k: re.compile(r"(?<![a-z])(?:" + "|".join(map(re.escape, words)) + r")(?![a-z])")
    for k, words in WORDS.items()
}


def _title_fields(name):
    title = norm(name)
    if re.search(r"\b(?:not|without|non)\b|非|不含", title):
        return
    for key, pattern in PATTERNS.items():
        text = title
        if key == "color":
            text = re.sub(r"\boff white\b|\bwhite house black market\b", "", text)
        if key == "material" and re.search(
            r"trim|blend|detail|lining|panel|faux|imitation|synthetic|vegan|look alike|仿|人造|like\b|free\b",
            title,
        ):
            continue
        data = {WORDS[key][v] for v in pattern.findall(text)}
        if data and (len(data) == 1 or key in {"season", "occasion"}):
            yield key, sorted(data)


def _score(raw):
    try:
        value = float(raw)
        return value if 0 <= value <= 1 else 0.0
    except (ValueError, TypeError):
        return 0.0


def fuse(name, color, attributes, features=()):
    """Confidence weights are policy thresholds, not calibrated probabilities."""
    from styleforge.services.catalog_attributes import MIN_VISUAL_CONFIDENCE

    wrapped = attributes.get("vision_analysis")
    if not isinstance(wrapped, dict):
        wrapped = {}
    direct = "confidence" in attributes or "raw_vision_type" in attributes
    visual = wrapped.get("attributes") or (attributes if direct else {})
    if not isinstance(visual, dict):
        visual = {}
    scores = visual.get("field_confidence")
    scores = scores if isinstance(scores, dict) else {}
    overall = _score(visual.get("confidence", wrapped.get("confidence")))
    collected = {}

    def add(key, raw, source, score):
        words = WORDS.get(key, {})
        data = sorted({words.get(v, v) for v in values(raw)})
        if data:
            collected.setdefault(key, []).append(dict(source=source, values=data, confidence=score))

    # A caption, subtype and color copied by batch recognition are one visual observation.
    generated = bool(visual.get("description") and name == str(visual["description"])[:32])
    copied = generated or (direct and "raw_vision_type" in attributes)
    if not generated:
        for key, labels in _title_fields(name):
            add(key, labels, "title", 0.85)
    if not (copied and norm(color) == norm(visual.get("primary_color"))):
        add("color", color, "catalog.color", 1.0)
    if not copied:
        tags = [v for v in features if isinstance(v, str) and norm(v) in WORDS["subtype"]]
        add("subtype", tags, "catalog.features", 0.9)
    for key in [*VOCAB, "style", "other"]:
        field = "primary_color" if key == "color" else key
        if not direct:
            add(key, attributes.get(field) or attributes.get(key), "attributes", 1.0)
        confidence = min(overall, _score(scores.get(field, scores.get(key, overall))))
        raw = visual.get(field)
        if key == "sleeve_length" and norm(raw) in {"short", "long"}:
            raw = norm(raw) + " sleeve"
        add(key, raw, "vision", confidence)
    result = {}
    for key, evidence in collected.items():
        active = [e for e in evidence if e["confidence"] >= MIN_VISUAL_CONFIDENCE]
        best = max(active or evidence, key=lambda e: e["confidence"])
        multi = key in {"season", "occasion", "style"}
        conflict = any(
            (not multi and len(e["values"]) > 1)
            or not set(e["values"]).intersection(best["values"])
            for e in active
        )
        visual_only = all(e["source"] == "vision" for e in active)
        tentative = not active or (
            visual_only
            and (
                key not in {"color", "subtype", "pattern", "fit", "sleeve_length"}
                or best["confidence"] < 0.85
                or (key != "color" and key not in scores)
            )
        )
        status = "conflict" if conflict else "tentative" if tentative else "confirmed"
        result[key] = {**best, "status": status, "evidence": evidence}
    return result


def snapshot(item):
    profile = getattr(item, "lookup_profile", None)
    if profile is not None:
        return profile
    result = fuse(
        item.name, item.color, getattr(item, "attributes", {}) or {}, getattr(item, "features", ())
    )
    if getattr(item, "color_conflict", False) and "color" in result:
        result["color"]["status"] = "conflict"
    return result


def assess(profile, facet):
    key = facet.field
    entry = profile.get(key)
    if not entry or entry.get("status", "confirmed") != "confirmed":
        return "unknown"
    choices = set(entry["values"])
    value = norm(facet.value)
    value = WORDS.get(key, {}).get(value, value)
    hit = (
        value in choices
        or norm(facet.source) in choices
        or (key == "season" and "all season" in choices)
    )
    if not hit and (
        key in {"season", "occasion", "style", "other"}
        or (facet.exclude and entry["source"] == "title" and key == "material")
    ):
        return "unknown"
    return "matched" if hit != facet.exclude else "different"
