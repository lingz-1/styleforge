"""Build a query-independent attribute snapshot without changing the source catalog."""

import re

VOCAB = {
    "color": "black white brown gray blue red purple green pink orange beige cream yellow navy gold silver tan ivory burgundy khaki taupe teal turquoise violet coral maroon lavender olive",
    "material": "leather suede canvas knit cotton denim wool wool_blend silk linen chiffon velvet polyester satin nylon lace cashmere",
    "pattern": "striped floral plaid solid dotted printed leopard",
    "fit": "loose slim regular straight",
    "sleeve_length": "long_sleeve short_sleeve sleeveless",
    "subtype": "clutch backpack tote sneakers boots sandals pumps heels flats loafers coat parka blouse t_shirt shirt cardigan hoodie blazer jeans travel_bag long_pants",
    "season": "winter summer spring fall",
    "occasion": "travel party outdoor sport commute ceremony wedding date",
}
ALIASES = {
    "t_shirt": "tee tshirt T恤",
    "black": "黑色 negro noir",
    "white": "白色 blanc blanco",
    "brown": "棕色",
    "gray": "grey 灰色",
    "red": "红色",
    "blue": "蓝色",
    "navy": "dark_blue navy_blue 藏青色",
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
    "wool_blend": "羊毛混纺 wool_mix",
    "striped": "stripes stripe pinstripe pinstriped 条纹",
    "floral": "碎花",
    "solid": "plain 纯色",
    "plaid": "checked checkered 格纹",
    "loose": "oversized relaxed 宽松",
    "slim": "skinny fitted 修身 紧身",
    "long_sleeve": "long_sleeved long_sleeves 长袖",
    "short_sleeve": "short_sleeved short_sleeves 短袖",
    "sleeveless": "无袖",
    "clutch": "手拿包",
    "sneakers": "sneaker trainers 运动鞋 运动休闲鞋",
    "long_pants": "full_length_pants full_length_trousers 长裤",
    "travel_bag": "travel_bags 旅行包",
    "coat": "coats 大衣",
    "parka": "parkas 派克大衣",
    "boots": "boot 靴子",
    "summer": "夏季",
    "winter": "冬季",
    "sport": "sports athletic 运动",
    "commute": "workwear 通勤",
    "travel": "旅行",
    "party": "聚会 派对",
    "outdoor": "outdoors 户外",
    "ceremony": "仪式",
    "date": "date_night 约会",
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
    k: re.compile(
        r"(?<![a-z])(?:" + "|".join(map(re.escape, sorted(words, key=len, reverse=True))) + r")(?![a-z])"
    )
    for k, words in WORDS.items()
}

_NEGATED = re.compile(r"\b(?:not|without|non|no)\b|非|不含|不是")
_STYLING = re.compile(
    r"\b(?:pair(?:ed|ing)?|team(?:ed|ing)?|style[ds]?|wear|layer|complete|match|go(?:es)?|shown)\b"
    r"[^.!?]{0,48}\b(?:with|over|under|alongside)\b|\b(?:wear it|try it with)\b|建议搭配|搭配|配以"
)
_ACCENT = re.compile(
    r"\b(?:lining|sole|laces?|midsole|outsole|insoles?|buttons?|piping|stitching|panels?|"
    r"trims?|accents?|embroidery|logo|hardware|detail(?:s)?|prints?)\b|里料|内衬|装饰|鞋底|拼接"
)
_FAUX = re.compile(r"\b(?:faux|imitation|synthetic|vegan|mock|look alike|like|free)\b|仿|人造")
_COLOR = PATTERNS["color"].pattern
_MATERIAL = PATTERNS["material"].pattern
_GARMENT = (
    r"(?:pants|leggings|jeans|trousers|skirt|dress|shirt|blouse|hoodie|tee|jacket|coat|sweater|"
    r"top|shorts|t shirt|oxfords?|boots?|booties|flats?|pumps?|sandals?|shoes?|sneakers?|"
    r"bags?|totes?|upper|colourway|colorway)\b"
)
_PRODUCT_COLOR = re.compile(
    rf"(?:\bcolou?r\s*[:：]\s*|颜色\s*[:：]\s*|(?:^|[.;])\s*(?:in )?)"
    rf"(?:(?:light|dark|royal|bright|jet|pale|deep|heather)\s+)?{_COLOR}"
    rf"|{_COLOR}(?:\s+[a-z]+){{0,3}}\s+{_GARMENT}"
)
_PRODUCT_MATERIAL = re.compile(
    rf"(?:\b100\s*%\s*|(?:material|材质|面料)\s*[:：]\s*){_MATERIAL}"
    rf"|{_MATERIAL}(?:\s+(?:ankle|skinny|cropped|stretch|slim|midi|maxi|fabric))?\s+{_GARMENT}"
    rf"|(?:^|[.;])\s*(?:{_COLOR}\s+)?{_MATERIAL}\s*(?:[.;]|$)"
)
_MAIN_FABRIC = re.compile(rf"({_MATERIAL})\s+{_GARMENT}")
_COLOR_SPEC = re.compile(r"(?:\bcolou?r|颜色)\s*[:：]\s*(.+)$")
_COMPOUND_LABEL = re.compile(r"[a-z]\s*/\s*[a-z]")


def _material_text(text):
    # A blend is its own composition, never evidence of pure wool.
    text = re.sub(r"\b(?:cashmere wool|wool cashmere) blend\b", "wool blend", text)
    if _FAUX.search(text) or re.search(r"trim|detail|lining|panel|里料|拼接|装饰", text):
        return ""
    if "blend" in text and not re.search(r"\bwool blend\b", text):
        return ""
    return text


def _title_fields(name):
    title = norm(name)
    if _NEGATED.search(title):
        return
    for key, pattern in PATTERNS.items():
        text = title
        if key == "color":
            text = re.sub(r"\boff white\b|\bwhite house black market\b", "", text)
        if key == "material":
            text = _material_text(title)
        if key == "occasion":
            text = re.sub(r"\bopening ceremony\b", "", title)
        data = {WORDS[key][v] for v in pattern.findall(text)}
        if data and (len(data) == 1 or key in {"season", "occasion"}):
            yield key, sorted(data)


def _description_fields(description):
    """Read explicit product specifications, never styling recommendations."""
    text = norm(description)[:4000]
    if not text:
        return
    evidence = {}
    main_fabrics = set()
    for part in re.split(r"[.;!?\n。；]", text):
        part = _STYLING.split(part, maxsplit=1)[0].strip()
        if not part or _NEGATED.search(part) or _COMPOUND_LABEL.search(part):
            continue
        if re.search(r"\b(?:shop|including|selection of|available in|choose from)\b", part):
            continue
        accent = _ACCENT.search(part)
        color_spec = _COLOR_SPEC.search(part)
        color_clause = color_spec[0] if color_spec else part
        if (
            (not accent or (color_spec and not _ACCENT.search(color_clause)))
            and _PRODUCT_COLOR.search(color_clause)
            and not re.search(r"\boff white\b", color_clause)
        ):
            evidence.setdefault("color", set()).update(PATTERNS["color"].findall(color_clause))
        # Keep track of contradictory garment-level materials even when a
        # sentence also mentions the collar or other decorative elements.
        main_fabrics.update(WORDS["material"][x] for x in _MAIN_FABRIC.findall(part))
        if not accent:
            material = _material_text(part)
            if _PRODUCT_MATERIAL.search(material) or re.search(r"\bwool blend\b", material):
                evidence.setdefault("material", set()).update(PATTERNS["material"].findall(material))
        if not re.search(r"\b(?:other|matching|optional|removable)\b|可拆卸", part):
            evidence.setdefault("sleeve_length", set()).update(PATTERNS["sleeve_length"].findall(part))
        if re.search(r"\b(?:spring|summer|fall|winter) (?:season|months|weather)\b", part):
            evidence.setdefault("season", set()).update(PATTERNS["season"].findall(part))
        for match in re.finditer(r"(?:pattern(?: type)?|图案|花型)\s*[:：]\s*(\w+)", part):
            if match[1] in WORDS["pattern"]:
                evidence.setdefault("pattern", set()).add(match[1])
    for key, raw in evidence.items():
        labels = {WORDS[key][token] for token in raw}
        if key == "material" and main_fabrics - labels:
            continue
        if len(labels) == 1:
            yield key, labels


def _score(raw):
    try:
        value = float(raw)
        return value if 0 <= value <= 1 else 0.0
    except (ValueError, TypeError):
        return 0.0


def fuse(name, color, attributes, features=(), *, description=""):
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
        if key == "sleeve_length":
            data = [v + " sleeve" if v in {"long", "short"} else v for v in data]
        if data:
            collected.setdefault(key, []).append(dict(source=source, values=data, confidence=score))

    # A caption, subtype and color copied by batch recognition are one visual observation.
    generated = bool(visual.get("description") and name == str(visual["description"])[:32])
    copied = generated or (direct and "raw_vision_type" in attributes)
    if not generated:
        for key, labels in _title_fields(name):
            add(key, labels, "title", 0.85)
    # Automatically generated captions must retain their visual confidence.
    if description and not copied and norm(description) != norm(visual.get("description")):
        for key, labels in _description_fields(description):
            if key == "color" and len(set(PATTERNS[key].findall(norm(name)))) > 1:
                continue
            add(key, labels, "catalog.description", 0.8)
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
        item.name, item.color, getattr(item, "attributes", {}) or {}, getattr(item, "features", ()),
        description=getattr(item, "description", ""),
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
        or (key == "subtype" and value == "coat" and "parka" in choices)
    )
    if not hit and (
        key in {"season", "occasion", "style", "other"}
        or (facet.exclude and entry["source"] in {"title", "catalog.description"} and key == "material")
    ):
        return "unknown"
    return "matched" if hit != facet.exclude else "different"
