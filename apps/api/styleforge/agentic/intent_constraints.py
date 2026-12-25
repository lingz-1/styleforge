"""Deterministic checks for explicit outfit requirements.

The LLM remains responsible for taste and trade-offs.  This module only turns
requirements with an objective wardrobe representation (for example
``comfortable`` footwear for long standing) into a small, auditable gate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

from styleforge.core.categories import infer_slot
from styleforge.core.request_parser import COLOR_ALIASES


def latest_revision_text(request: str) -> str:
    """Return the latest user revision from a cumulative multi-turn request."""
    text = (request or "").lower()
    if "本轮补充：" in text:
        return text.rsplit("本轮补充：", 1)[1].strip()
    return text


def requested_positive_color(request: str) -> str:
    """Return the latest explicit colour that is not locally negated."""
    text = (request or "").casefold()
    matches: list[tuple[int, str]] = []
    for canonical, aliases in COLOR_ALIASES.items():
        for alias in aliases:
            start = 0
            while True:
                index = text.find(alias.casefold(), start)
                if index < 0:
                    break
                prefix = text[max(0, index - 8):index]
                if not re.search(r"(?:别用|不要|不穿|别穿|避开|排除)$", prefix):
                    matches.append((index, canonical))
                start = index + len(alias)
    return max(matches)[1] if matches else ""


def explicit_modify_target_slots(request: str) -> list[str]:
    """Return slots explicitly targeted by a local outfit revision."""
    text = latest_revision_text(request)
    exclusive = re.search(
        r"(?:只|仅)(?:把|将)?(?P<target>[^，。；]{1,48}?)(?:换成|替换为|改成|换掉|更换|换)",
        text,
    )
    if exclusive is not None:
        text = exclusive.group("target")
    rules = (
        ("footwear", ("鞋", "靴", "footwear", "shoe")),
        ("outerwear", ("外套", "外搭", "大衣", "风衣", "夹克", "coat", "jacket")),
        ("top", ("上衣", "衬衫", "毛衣", "top", "shirt")),
        ("bottom", ("下装", "裤", "半身裙", "bottom", "pants", "skirt")),
        ("one_piece", ("连衣裙", "裙装", "dress")),
        ("bag", ("包", "手袋", "bag")),
        ("accessory", ("配饰", "首饰", "胸针", "围巾", "accessory", "jewelry")),
    )
    targets: list[str] = []
    for slot, markers in rules:
        mentioned = [marker for marker in markers if marker in text]
        if not mentioned:
            continue
        preserved = any(
            re.search(
                rf"(?:保留|留着|别动|不动|别换|不换)[^，。；]{{0,12}}{re.escape(marker)}"
                rf"|{re.escape(marker)}[^，。；]{{0,12}}(?:保留|留着|别动|不动|别换|不换)",
                text,
            )
            for marker in mentioned
        )
        prohibited_add = any(
            re.search(rf"(?:别|不要|不)(?:再)?加[^，。；]{{0,8}}{re.escape(marker)}", text)
            for marker in mentioned
        )
        if not preserved and not prohibited_add:
            targets.append(slot)
    return targets


def missing_required_slots(items: Iterable[Any], required_slots: Iterable[str]) -> list[str]:
    """Check LLM-extracted canonical requirements without parsing user text."""
    present = {infer_slot(str(item.item_type)) for item in items}
    return list(dict.fromkeys(slot for slot in required_slots if slot not in present))


@dataclass(frozen=True, slots=True)
class FeatureRequirement:
    feature: str
    reason: str
    slot: str | None = None
    prohibited: bool = False


_FEATURE_TEXT_MARKERS: dict[str, tuple[str, ...]] = {
    "comfortable": (
        "comfortable", "comfort", "cushion", "padded insole", "lightweight",
        "flat", "loafer", "moccasin", "sneaker", "trainer", "running shoe",
        "舒适", "缓震", "软底", "平底", "乐福鞋", "运动鞋", "跑鞋",
    ),
    "cushioned": (
        "cushion", "padded insole", "air max", "running shoe", "trainer",
        "缓震", "气垫", "软底", "跑鞋", "训练鞋",
    ),
    "sport": (
        "sport", "athletic", "activewear", "training", "running", "basketball",
        "sneaker", "trainer", "legging", "运动", "训练", "跑步", "篮球", "球鞋",
    ),
    "formal": (
        "formal", "tailored", "office", "business", "blazer",
        "oxford", "loafer",
        "presentation", "正装", "西装", "西裤",
        "衬衫", "乐福鞋", "礼服",
    ),
    "casual": (
        "casual", "weekend", "off-duty", "boyfriend jean", "sneaker",
        "trainer", "休闲", "周末", "牛仔裤", "运动鞋",
    ),
    "practical": (
        "practical", "easy fit", "lightweight", "pocket", "support",
        "实用", "轻量", "口袋", "支撑",
    ),
    "warm": (
        "warm", "wool", "cashmere", "fleece", "insulated", "down coat",
        "puffer", "thermal", "faux fur", "shearling", "snow boot",
        "winter boot", "保暖", "羊毛", "羊绒", "抓绒", "羽绒", "雪地靴",
    ),
    "waterproof": (
        "waterproof", "water-resistant", "wellington boot", "rain boot",
        "gumboot", "防水", "拒水", "雨靴",
    ),
    "non_slip": ("non-slip", "non slip", "anti-slip", "防滑"),
    "low_impact": ("low impact", "low-impact", "低强度"),
    "minimal": ("minimal", "clean-lined", "简约", "极简"),
    "patterned": (
        "pattern", "print", "floral", "stripe", "striped", "check", "checked",
        "jacquard", "embroider", "embroidered", "crochet", "lace", "印花", "碎花",
        "条纹", "格纹", "提花", "刺绣", "钩编", "蕾丝",
    ),
    "textured": (
        "crocodile", "ostrich", "suede", "leather-trimmed", "faux suede",
        "鳄鱼纹", "鸵鸟皮", "麂皮", "绒面",
    ),
    "layered": (
        "tiered", "layered", "ruffle", "ruffled", "层叠", "荷叶边",
    ),
    "high_heels": (
        "high heel", "stiletto", "platform heel",
        "高跟鞋", "细高跟", "厚底高跟",
    ),
}

PROFESSIONAL_REQUEST_MARKERS = (
    "会议", "开会", "汇报", "客户", "办公室", "面试", "上班", "通勤",
    "meeting", "presentation", "office", "interview", "business", "workwear",
)

_STRICT_PROFESSIONAL_REQUEST_MARKERS = (
    "客户", "面试", "会议", "开会", "汇报", "评审", "商务",
    "client", "interview", "meeting", "presentation", "business",
)

_EXPLICIT_PROFESSIONAL_PHRASES = (
    "正式通勤", "正式办公", "正式工作", "专业通勤", "专业形象", "职业形象",
    "formal office", "formal work", "professional office", "professional look",
)

_PROFESSIONAL_POSITIVE_MARKERS = (
    "tailored", "trouser", "office", "business", "blazer", "shirt", "blouse",
    "oxford", "loafer", "flat", "padded insole", "西装", "西裤", "衬衫",
    "乐福鞋", "平底",
)

_PROFESSIONAL_CONFLICT_MARKERS_BY_SLOT = {
    "top": (
        "see-through", "transparent", "sheer", "mesh", "cutout",
        "off-the-shoulder", "off shoulder", "crop top", "sports bra",
        "sport bra", "activewear bra", "透明", "透视", "露肩", "镂空",
        "运动内衣",
    ),
    "one_piece": (
        "see-through", "transparent", "sheer", "mesh", "cutout",
        "off-the-shoulder", "off shoulder", "透明", "透视", "露肩", "镂空",
    ),
    "outerwear": (
        "see-through", "transparent", "sheer", "mesh", "cutout",
        "透明", "透视", "镂空",
    ),
    "bottom": (
        "distressed", "destroyed", "boyfriend jean", "legging", "shorts",
        "破洞", "短裤",
    ),
    "footwear": (
        "stiletto", "metallic block heel", "sandal", "open-toe", "open toe",
        "120mm", "5 inches", "细高跟", "露趾",
    ),
}

_PROFESSIONAL_SOFT_RISK_MARKERS = (
    "casual", "date-night", "party", "romantic", "club", "beach", "vacation",
    "休闲", "约会", "派对", "浪漫", "海滩", "度假",
)

_COLD_WEATHER_REQUEST_MARKERS = (
    "降温", "保暖", "寒冷", "冷天", "气温较低", "低温", "冬季",
    "cold", "warm", "winter",
)

_COLD_FOOTWEAR_CONFLICT_MARKERS = (
    "open-toe", "open toe", "sandal", "露趾", "凉鞋",
)

_RAIN_REQUEST_MARKERS = (
    "下雨", "雨天", "有雨", "防雨", "rain", "rainy",
)

_RAIN_WEAK_OUTERWEAR_MARKERS = (
    "sweater", "cardigan", "knit", "毛衣", "针织开衫",
)

_RAIN_DELICATE_ONE_PIECE_MARKERS = (
    "silk", "slip dress", "丝绸", "真丝", "吊带裙",
)

_RELAXED_OUTDOOR_REQUEST_MARKERS = (
    "户外", "烧烤", "野餐", "露营", "outdoor", "barbecue", "picnic", "camping",
)

_RELAXED_OUTDOOR_DELICATE_MARKERS = (
    "silk", "satin", "slip dress", "丝绸", "真丝", "缎面", "吊带裙",
)


def _contains_feature_marker(text: str, marker: str) -> bool:
    """Match ASCII garment terms as words, never accidental substrings.

    ``shirt`` must match ``shirts`` but not ``sweatshirt``; the old substring
    check incorrectly turned sweatshirts into formal shirts and materially
    distorted grounded recovery ranking.
    """
    if marker.isascii():
        return bool(
            re.search(
                rf"(?<![a-z0-9]){re.escape(marker)}s?(?![a-z0-9])",
                text,
            )
        )
    return marker in text


def is_professional_request(request: str) -> bool:
    text = (request or "").lower()
    return any(marker in text for marker in PROFESSIONAL_REQUEST_MARKERS)


def requires_professional_core_evidence(request: str) -> bool:
    """Whether the request needs a strict professional core evidence floor.

    Commute and ordinary office requests remain professional ranking contexts,
    but may legitimately use smart-casual pieces. Client, interview, meeting
    and explicit professional-work requests use the stronger availability-
    aware evidence check. Generic ``formal``/``正式`` cannot be used alone:
    wedding or event requests often ask for formal shoes without being work.
    """
    text = (request or "").lower()
    return any(marker in text for marker in _STRICT_PROFESSIONAL_REQUEST_MARKERS) or any(
        phrase in text for phrase in _EXPLICIT_PROFESSIONAL_PHRASES
    )


def is_rain_request(request: str) -> bool:
    """Whether the user explicitly describes rainy conditions."""
    text = (request or "").lower()
    return any(marker in text for marker in _RAIN_REQUEST_MARKERS)


def rain_item_risk(item: Any) -> int:
    """Return a literal-evidence risk score for rainy outdoor use.

    This is deliberately not a waterproof classifier. A coat with unknown
    waterproofing remains unknown, while a sweater as the only outer layer or
    a silk slip dress is a directly observable practical risk.
    """
    slot = infer_slot(str(getattr(item, "item_type", "")))
    text = " ".join(
        str(value or "").lower()
        for value in (
            getattr(item, "item_type", ""),
            getattr(item, "name", ""),
            getattr(item, "description", ""),
        )
    )
    if slot == "outerwear" and any(
        _contains_feature_marker(text, marker)
        for marker in _RAIN_WEAK_OUTERWEAR_MARKERS
    ):
        return 2
    if slot == "one_piece" and any(
        _contains_feature_marker(text, marker)
        for marker in _RAIN_DELICATE_ONE_PIECE_MARKERS
    ):
        return 2
    if slot == "one_piece" and _contains_feature_marker(text, "flowy"):
        return 1
    return 0


def relaxed_outdoor_item_risk(request: str, item: Any) -> int:
    """Return a soft practicality risk for relaxed outdoor occasions.

    This only uses literal garment material/construction facts. It is a
    fallback ranking signal, not a hard rejection or a semantic-router rule.
    """
    request_text = (request or "").lower()
    if not any(marker in request_text for marker in _RELAXED_OUTDOOR_REQUEST_MARKERS):
        return 0
    if infer_slot(str(getattr(item, "item_type", ""))) != "one_piece":
        return 0
    item_text = " ".join(
        str(value or "").lower()
        for value in (
            getattr(item, "item_type", ""),
            getattr(item, "name", ""),
            getattr(item, "description", ""),
        )
    )
    return int(
        any(
            _contains_feature_marker(item_text, marker)
            for marker in _RELAXED_OUTDOOR_DELICATE_MARKERS
        )
    )


def professional_item_signal(item: Any) -> tuple[int, int]:
    """Return literal positive/conflict evidence for professional scenarios."""
    slot = infer_slot(str(getattr(item, "item_type", "")))
    text = " ".join(
        str(value or "").lower()
        for value in (
            getattr(item, "item_type", ""),
            getattr(item, "name", ""),
            getattr(item, "description", ""),
        )
    )
    return (
        sum(_contains_feature_marker(text, marker) for marker in _PROFESSIONAL_POSITIVE_MARKERS),
        sum(
            _contains_feature_marker(text, marker)
            for marker in _PROFESSIONAL_CONFLICT_MARKERS_BY_SLOT.get(slot, ())
        ),
    )


def professional_style_risk(item: Any) -> int:
    """Return soft, explicit style tension for professional requests.

    These labels are not hard conflicts: a casual or party-associated garment
    can still work in a creative office.  They are only used to rank otherwise
    valid cores and to avoid overriding a Critic rejection as a false negative.
    """
    evidence = item_feature_evidence(item)
    text = " ".join(
        str(value or "").lower()
        for value in (
            getattr(item, "item_type", ""),
            getattr(item, "name", ""),
            getattr(item, "description", ""),
        )
    )
    matched = {
        marker
        for marker in _PROFESSIONAL_SOFT_RISK_MARKERS
        if marker in evidence or _contains_feature_marker(text, marker)
    }
    return len(matched)


def professional_core_support(items: Iterable[Any]) -> tuple[int, int]:
    """Count core outfit slots backed by literal professional-wear evidence.

    This is evidence coverage, not an aesthetic verdict. Optional bags,
    accessories and outerwear do not inflate it; an unsupported catalog field
    therefore lowers confidence without being turned into a hard conflict.
    """
    by_slot: dict[str, list[Any]] = {}
    for item in items:
        by_slot.setdefault(
            infer_slot(str(getattr(item, "item_type", ""))),
            [],
        ).append(item)
    required_slots = (
        ("one_piece", "footwear")
        if by_slot.get("one_piece")
        else ("top", "bottom", "footwear")
    )
    supported = 0
    for slot in required_slots:
        slot_items = by_slot.get(slot, [])
        if any(
            professional_item_signal(item)[0] > 0
            or "formal" in item_feature_evidence(item)
            for item in slot_items
        ):
            supported += 1
    return supported, len(required_slots)


def professional_core_evidence_floor(
    items: Iterable[Any],
    available_items: Iterable[Any],
) -> tuple[int, int, int]:
    """Return selected support, required slots and an availability-aware floor."""
    selected_support, required = professional_core_support(items)
    available_by_slot: dict[str, list[Any]] = {}
    for item in available_items:
        if professional_item_signal(item)[1] > 0:
            continue
        available_by_slot.setdefault(
            infer_slot(str(getattr(item, "item_type", ""))),
            [],
        ).append(item)

    def slot_support(slot: str) -> int:
        return int(
            any(
                professional_item_signal(item)[0] > 0
                or "formal" in item_feature_evidence(item)
                for item in available_by_slot.get(slot, ())
            )
        )

    best_available = 0
    if available_by_slot.get("one_piece") and available_by_slot.get("footwear"):
        best_available = max(
            best_available,
            slot_support("one_piece") + slot_support("footwear"),
        )
    if all(available_by_slot.get(slot) for slot in ("top", "bottom", "footwear")):
        best_available = max(
            best_available,
            sum(slot_support(slot) for slot in ("top", "bottom", "footwear")),
        )
    return selected_support, required, min(2, required, best_available)


def cold_weather_item_conflict(request: str, item: Any) -> bool:
    """Reject literal open footwear only when the request explicitly says cold."""
    request_text = (request or "").lower()
    if not any(marker in request_text for marker in _COLD_WEATHER_REQUEST_MARKERS):
        return False
    return open_footwear_conflict(item)


def open_footwear_conflict(item: Any) -> bool:
    """Check catalog evidence without inferring the user's weather."""
    if infer_slot(str(getattr(item, "item_type", ""))) != "footwear":
        return False
    item_text = " ".join(
        str(value or "").lower()
        for value in (
            getattr(item, "item_type", ""),
            getattr(item, "name", ""),
            getattr(item, "description", ""),
        )
    )
    return any(
        _contains_feature_marker(item_text, marker)
        for marker in _COLD_FOOTWEAR_CONFLICT_MARKERS
    )


def item_feature_evidence(item: Any) -> set[str]:
    """Return explicit plus conservatively inferred catalog features.

    Public/imported wardrobe rows often have an empty ``features`` array while
    their name and description still state facts such as ``stiletto``,
    ``padded insole`` or ``sports leggings``.  Those literal facts are safe to
    use in deterministic gates; no visual or brand-based property is guessed.
    """
    evidence = {str(feature).lower() for feature in getattr(item, "features", ())}
    text = " ".join(
        str(value or "")
        for value in (
            getattr(item, "item_type", ""),
            getattr(item, "name", ""),
            getattr(item, "description", ""),
        )
    ).lower()
    for feature, markers in _FEATURE_TEXT_MARKERS.items():
        if any(_contains_feature_marker(text, marker) for marker in markers):
            evidence.add(feature)
    # A platform or boot shaft measurement is not a heel measurement.
    height = r"(?<![\w.])(?:(?:[7-9]\d|1\d\d)(?:\.\d+)?\s*mm\b|[3-9](?:\.\d+)?[\s-]*(?:inches\b|inch\b|in\b|''|\"))"
    if "heel" in text and (
        re.search(r"\bheels?\b[\s:,-]*(?:(?:height|measures?|approximately|approx\.?|of|is)\s*[:~-]?\s*){0,4}" + height, text)
        or re.search(height + r"[\s-]*(?:block |stacked |stiletto )?heels?\b", text)
    ):
        evidence.add("high_heels")
    return evidence


def desired_features_for_request(request: str) -> set[str]:
    """Features useful for deterministic ranking and candidate recovery."""
    text = (request or "").lower()
    desired: set[str] = set()
    rules = (
        (("婚礼", "wedding"), ("wedding", "formal", "elegant")),
        (("约会", "date"), ("date", "evening", "elegant")),
        (
            (
                "通勤", "上班", "客户", "面试", "办公室", "会议", "开会", "汇报", "利落",
                "commute", "office", "meeting", "presentation",
            ),
            ("formal", "minimal", "practical"),
        ),
        (
            ("久站", "舒适", "耐走", "好走", "走很多", "适合步行", "comfortable", "walking"),
            ("comfortable",),
        ),
        (
            ("篮球", "训练", "健身", "跑步", "运动", "basketball", "training", "sport"),
            ("sport", "breathable", "cushioned", "non_slip"),
        ),
        (("下雨", "雨天", "有雨", "防水", "rain", "waterproof"), ("waterproof", "non_slip")),
        (("防滑", "non-slip", "non_slip"), ("non_slip",)),
        (("降温", "保暖", "寒冷", "冷天", "warm"), ("warm",)),
        (("简约", "极简", "minimal"), ("minimal",)),
        (
            ("休闲", "轻松", "周末", "casual", "weekend"),
            ("comfortable", "casual", "practical"),
        ),
        (("正式", "专业", "formal", "professional"), ("formal",)),
    )
    for markers, features in rules:
        if any(marker in text for marker in markers):
            desired.update(features)
    return desired


def explicit_feature_requirements(request: str) -> tuple[FeatureRequirement, ...]:
    """Return only requirements safe enough to enforce without LLM judgement."""
    text = (request or "").lower()
    requirements: list[FeatureRequirement] = []

    def add(feature: str, reason: str, slot: str | None = None) -> None:
        requirement = FeatureRequirement(feature=feature, reason=reason, slot=slot)
        if requirement not in requirements:
            requirements.append(requirement)

    if any(
        word in text
        for word in (
            "久站", "舒适", "耐走", "好走", "走很多", "适合步行", "comfortable", "walking",
        )
    ):
        add("comfortable", "久站或步行舒适", "footwear")
    if any(word in text for word in ("篮球", "basketball")):
        add("sport", "篮球运动")
        add("cushioned", "篮球缓震", "footwear")
    elif any(word in text for word in ("训练", "健身", "跑步", "运动", "training", "sport")):
        add("sport", "运动场景")
    if (
        re.search(r"鞋.{0,8}(?:适合|用于|满足).{0,6}(?:训练|健身|运动)", text)
        or re.search(r"(?:training|gym|sport).{0,12}(?:shoe|footwear)", text)
    ):
        add("sport", "鞋履必须适合训练或运动", "footwear")
    if any(word in text for word in ("健身房", "力量训练", "gym", "strength training")):
        add("sport", "健身或力量训练上装需适合活动", "top")
        add("sport", "健身或力量训练下装需适合活动", "bottom")
    elif any(word in text for word in ("瑜伽", "热身", "yoga")):
        add("sport", "瑜伽或热身上装需适合活动", "top")
        add("sport", "瑜伽或热身下装需适合活动", "bottom")
    if any(word in text for word in ("防水", "waterproof")):
        add("waterproof", "明确要求防水")
    if any(word in text for word in ("防滑", "non-slip", "non_slip")):
        add("non_slip", "明确要求防滑", "footwear")
    if any(word in text for word in ("降温", "保暖", "寒冷", "冷天", "warm")):
        add("warm", "明确要求保暖")
    if any(word in text for word in ("简约", "极简", "minimal")):
        add("minimal", "明确要求简约")
    negates_formal = any(
        phrase in text
        for phrase in (
            "不要正式",
            "别太正式",
            "不要太正式",
            "太正式了",
            "不那么正式",
            "更休闲",
        )
    )
    if not negates_formal and any(
        word in text
        for word in (
            "正式", "专业", "客户", "面试", "办公室", "会议", "开会", "汇报", "利落",
            "formal", "professional", "office", "meeting", "presentation",
        )
    ):
        add("formal", "明确要求正式或专业")
    if any(
        phrase in text
        for phrase in (
            "不要高跟", "别穿高跟", "避免高跟", "无高跟", "no high heel",
            "without high heel", "户外烧烤", "篮球训练", "跑步训练", "户外露营",
        )
    ):
        requirement = FeatureRequirement(
            feature="high_heels",
            reason="场景或请求明确排除高跟鞋",
            slot="footwear",
            prohibited=True,
        )
        if requirement not in requirements:
            requirements.append(requirement)
    return tuple(requirements)


def missing_feature_requirements(
    request: str,
    selected_items: Iterable[Any],
    *,
    available_items: Iterable[Any] | None = None,
) -> list[FeatureRequirement]:
    """Check requirements against authoritative catalog item metadata."""
    items = list(selected_items)
    available = list(available_items) if available_items is not None else None
    missing: list[FeatureRequirement] = []
    for requirement in explicit_feature_requirements(request):
        if not requirement.prohibited and requirement.feature not in {
            "comfortable",
            "sport",
            "cushioned",
            "waterproof",
            "non_slip",
            "warm",
        }:
            # Formality and minimalism are taste judgements. They remain useful
            # ranking signals but must not become deterministic environment
            # failures; the independent Critic owns those trade-offs.
            continue

        def eligible(source: list[Any]) -> list[Any]:
            if requirement.slot is None:
                return source
            return [
                item
                for item in source
                if infer_slot(str(getattr(item, "item_type", ""))) == requirement.slot
            ]

        def satisfied(source: list[Any]) -> bool:
            return any(requirement.feature in item_feature_evidence(item) for item in eligible(source))

        if requirement.prohibited:
            if satisfied(items):
                missing.append(requirement)
            continue

        # Older/imported wardrobes may have no feature annotations at all. A
        # deterministic gate cannot truthfully reject in that situation.
        if available is not None and not satisfied(available):
            # Objective safety/performance requirements should make the request
            # infeasible when the wardrobe contains literal metadata but no
            # matching item. Subjective style labels still defer to the Critic.
            if requirement.feature not in {"sport", "cushioned", "waterproof", "non_slip"}:
                continue
        if not satisfied(items):
            missing.append(requirement)
    return missing


def unavailable_feature_requirements(
    request: str,
    available_items: Iterable[Any],
) -> list[FeatureRequirement]:
    """Return objective hard requirements the wardrobe cannot satisfy at all."""
    available = list(available_items)
    objective = {"sport", "cushioned", "waterproof", "non_slip"}
    missing: list[FeatureRequirement] = []
    for requirement in explicit_feature_requirements(request):
        if requirement.prohibited or requirement.feature not in objective:
            continue
        eligible = available
        if requirement.slot is not None:
            eligible = [
                item
                for item in available
                if infer_slot(str(getattr(item, "item_type", ""))) == requirement.slot
            ]
        if not any(requirement.feature in item_feature_evidence(item) for item in eligible):
            missing.append(requirement)
    return missing


__all__ = [
    "FeatureRequirement",
    "cold_weather_item_conflict",
    "desired_features_for_request",
    "explicit_feature_requirements",
    "item_feature_evidence",
    "is_professional_request",
    "is_rain_request",
    "professional_core_support",
    "professional_core_evidence_floor",
    "professional_item_signal",
    "professional_style_risk",
    "requires_professional_core_evidence",
    "rain_item_risk",
    "missing_feature_requirements",
    "unavailable_feature_requirements",
]
