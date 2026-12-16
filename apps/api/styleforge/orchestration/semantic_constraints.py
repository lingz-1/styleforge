"""Execute bounded predicates extracted by the LLM, never classify requests."""

from __future__ import annotations

import re
import unicodedata
from itertools import combinations
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from styleforge.core.categories import OutfitSlot, infer_slot
from styleforge.core.garment_attributes import SUBTYPE_RULES
from styleforge.core.request_parser import (
    _find_required_item_types,
    _find_subtype_constraints,
)
from styleforge.core.taxonomy import CATEGORY_LABELS, SUBTYPE_LABELS


_SLOT_LABELS = {
    "top": "上衣 上装", "bottom": "下装", "one_piece": "连体单品",
    "footwear": "鞋 鞋履", "outerwear": "外套 外层", "bag": "包",
    "accessory": "配饰",
}

_SLOT_SOURCE_ANCHORS: dict[str, tuple[str, ...]] = {
    # ``裙装`` intentionally anchors the source phrase but is not injected
    # into item evidence: a jumpsuit is one_piece without being a dress.
    "one_piece": ("裙装",),
}

_EXPLICIT_MUST_MARKERS = re.compile(
    r"(?:必须|务必|一定要|只能|指定|不可缺少|must|required|only)", re.IGNORECASE,
)
_RELAXABLE_VISUAL_TERMS = frozenset({
    # Colors.
    "black", "white", "grey", "gray", "red", "blue", "green", "yellow",
    "pink", "purple", "brown", "beige", "navy", "burgundy", "wine", "oxblood",
    "黑", "黑色", "白", "白色", "灰", "灰色", "红", "红色", "蓝", "蓝色",
    "绿", "绿色", "黄", "黄色", "粉", "粉色", "紫", "紫色", "棕", "棕色", "酒红", "酒红色",
    # Observable materials, decoration, silhouette, and length.
    "lace", "leather", "denim", "silk", "silky", "chiffon", "velvet", "knit",
    "knitted", "wool", "cotton", "linen", "satin", "floral", "sequins", "sequin",
    "蕾丝", "皮革", "牛仔", "丝质", "真丝", "雪纺", "天鹅绒", "针织", "羊毛", "棉", "亚麻",
    "花卉", "亮片", "short", "cropped", "long", "midi", "maxi", "mini",
    "high waist", "high waisted", "high-waisted", "loose", "oversized", "fitted",
    "短款", "长款", "中长", "高腰", "宽松", "修身", "紧身",
})

_EXPLICIT_MATERIAL_TERMS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("皮革材质", "leather faux-leather", ("faux leather", "vegan leather", "leather", "皮革", "真皮", "仿皮")),
    ("蕾丝材质", "lace", ("lace", "蕾丝")),
    ("牛仔材质", "denim", ("denim", "牛仔")),
    ("丝质", "silk silky", ("silky", "silk", "真丝", "丝质")),
    ("雪纺材质", "chiffon", ("chiffon", "雪纺")),
    ("天鹅绒材质", "velvet", ("velvet", "天鹅绒", "丝绒")),
    ("针织材质", "knit knitted", ("knitted", "knit", "针织")),
    ("羊毛材质", "wool", ("wool", "羊毛")),
    ("棉质", "cotton", ("cotton", "棉质")),
    ("亚麻材质", "linen", ("linen", "亚麻")),
    ("缎面材质", "satin", ("satin", "缎面")),
    ("亮片元素", "sequin sequins", ("sequins", "sequin", "亮片")),
)

_EXPLICIT_VISIBLE_GOALS: tuple[
    tuple[str, str, tuple[str, ...], tuple[str, ...]], ...
] = (
    ("黑色", "整体搭配应明显体现黑色", ("黑色", "black"), ("black",)),
    ("白色", "整体搭配应明显体现白色", ("白色", "white"), ("white",)),
    ("灰色", "整体搭配应明显体现灰色", ("灰色", "grey", "gray"), ("grey", "gray")),
    ("米色", "整体搭配应明显体现米色", ("米色", "beige"), ("beige", "cream")),
    ("酒红色", "整体搭配应明显体现酒红色", ("酒红色", "酒红", "burgundy"), ("burgundy", "wine")),
    ("花卉", "整体搭配应明显体现花卉元素", ("花卉", "floral"), ("floral", "flower")),
)

_NEGATED_ATTRIBUTE_PREFIX = re.compile(
    r"(?:不要|不需要|无需|避免|排除|拒绝|禁止|no|not|without|avoid)\s*$",
    re.IGNORECASE,
)


EvidenceTerm = Annotated[str, Field(min_length=1, max_length=80)]
ProductCapability = Literal[
    "other",
    "comfort",
    "warmth",
    "training",
    "water_resistance",
    "traction",
    "breathability",
    "mobility",
]


_CAPABILITY_EVIDENCE_TERMS: dict[str, tuple[str, ...]] = {
    "comfort": (
        "久站", "长时间站立", "缓震", "足弓支撑",
        "comfort", "comfortable", "cushion", "cushioned", "cushioning",
        "support", "supportive", "padded", "insole",
    ),
    "warmth": (
        "warm", "thermal", "insulated", "insulation", "wool", "cashmere",
        "down", "padded", "fleece",
    ),
    "training": (
        "training", "workout", "gym", "sport", "athletic", "support",
        "traction", "flexible", "stability",
    ),
    "water_resistance": (
        "waterproof", "water resistant", "water-repellent", "rainproof",
        "sealed seam",
    ),
    "traction": (
        "non slip", "slip resistant", "traction", "grip", "grippy",
        "rubber outsole",
    ),
    "breathability": (
        "breathable", "ventilation", "ventilated", "mesh", "moisture wicking",
    ),
    "mobility": (
        "stretch", "stretchy", "flexible", "elastic", "range of motion",
    ),
}

_STANDING_COMFORT_MARKERS = (
    "久站", "站很久", "连续站", "长时间站", "standing", "stand for", "on my feet",
)

_STRONG_COMFORT_EVIDENCE_CONCEPTS: tuple[frozenset[str], ...] = (
    frozenset({"comfort", "comfortable"}),
    frozenset({"cushion", "cushioned", "cushioning"}),
    frozenset({"support", "supportive", "arch support"}),
)

_CAPABILITY_LEGACY_FEATURES: dict[str, frozenset[str]] = {
    "comfort": frozenset({"comfortable", "cushioned"}),
    "warmth": frozenset({"warm"}),
    "training": frozenset({"sport", "cushioned"}),
    "water_resistance": frozenset({"waterproof"}),
    "traction": frozenset({"non_slip"}),
}


class SemanticSlotChoice(BaseModel):
    """Each grounded group requires at least one slot, not every member."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    source_text: str = Field(min_length=1, max_length=160)
    slots: list[OutfitSlot] = Field(min_length=2, max_length=7)

    @model_validator(mode="after")
    def distinct_slots(self) -> "SemanticSlotChoice":
        if len(set(self.slots)) != len(self.slots):
            raise ValueError("Slot choices must have distinct alternatives")
        return self


def slot_choice_issues(present_slots: Any, choices: list[Any] | None) -> list[str]:
    """Execute the parsed OR groups; never interpret natural-language input."""
    present = set(present_slots)
    parsed = [choice if isinstance(choice, SemanticSlotChoice)
              else SemanticSlotChoice.model_validate(choice) for choice in choices or []]
    return ["缺少用户明确要求的任一类别：" + "或".join(choice.slots)
            for choice in parsed if not present.intersection(choice.slots)]


class SemanticFitGoal(BaseModel):
    """A grounded assessment objective, never a literal inventory predicate."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    slot: OutfitSlot | Literal["outfit"]
    source_text: str = Field(min_length=1, max_length=160)
    goal: str = Field(min_length=1, max_length=160)
    priority: Literal["required", "preferred"]
    evidence_basis: Literal["visible_assessment", "product_verification"]
    capability: ProductCapability = "other"
    verification_terms: list[EvidenceTerm] = Field(default_factory=list, max_length=8)


class SemanticItemConstraint(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    slot: OutfitSlot
    source_text: str = Field(min_length=1, max_length=160)
    include_any: list[EvidenceTerm] = Field(max_length=8)
    exclude_any: list[EvidenceTerm] = Field(max_length=8)

    @model_validator(mode="after")
    def nonempty_predicate(self) -> "SemanticItemConstraint":
        if not self.include_any and not self.exclude_any:
            raise ValueError("A semantic item constraint needs evidence terms")
        return self


def normalize_evidence(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"\s+", " ", re.sub(r"[-_/]+", " ", text)).strip()


def parse_item_constraints(values: list[Any] | None) -> list[SemanticItemConstraint]:
    return [value if isinstance(value, SemanticItemConstraint)
            else SemanticItemConstraint.model_validate(value) for value in values or []]


def _grounded_source_text(request: str, terms: tuple[str, ...]) -> str:
    normalized_request = normalize_evidence(request)
    matches = [
        term for term in terms
        if term and normalize_evidence(term) in normalized_request
    ]
    return max(matches, key=len, default=request[:160])[:160]


def unavailable_categories(request: str) -> list[SemanticItemConstraint]:
    """Only explicit, unqualified exclusions of optional categories."""
    result = []
    for kind, label in (("hats", "帽子"), ("eyewear", "眼镜"), ("belts", "腰带"),
                        ("earrings", "耳环"), ("bag", "包包")):
        match = re.search(
            rf"(?:^|[，,。！？!?；;\s]|我|今天|这次)(?:没带|没有|没|不戴|不带|不想戴|不要戴|别戴|不用戴|不需要){label}"
            rf"(?=$|[，,。！？!?；;\s]|怎么|如何|能不能|可以吗|行吗|也行吗)", request,
        )
        if match:
            result.append(SemanticItemConstraint(slot=infer_slot(kind), source_text=match.group().lstrip("，,。！？!?；; "),
                                                 include_any=[], exclude_any=[kind]))
    return result


def explicit_category_constraints(request: str) -> list[SemanticItemConstraint]:
    """Recover explicit narrow garment nouns that an LLM route may omit.

    This parser only adds literal catalog categories/subtypes present in the
    request. It never infers colors, materials, occasions, or style goals.
    """

    normalized = normalize_evidence(request)
    required_types = _find_required_item_types(normalized)
    required_subtypes, _ = _find_subtype_constraints(normalized)
    constraints: list[SemanticItemConstraint] = []
    for slot, item_types in required_types.items():
        if len(item_types) != 1:
            continue
        item_type = item_types[0]
        labels = CATEGORY_LABELS.get(item_type, ())
        terms = tuple(dict.fromkeys((item_type, *labels)))
        constraints.append(SemanticItemConstraint(
            slot=slot,
            source_text=_grounded_source_text(request, terms),
            include_any=list(terms),
            exclude_any=[],
        ))
    for slot, subtypes in required_subtypes.items():
        if len(subtypes) != 1:
            continue
        subtype = subtypes[0]
        rule = SUBTYPE_RULES[subtype]
        labels = SUBTYPE_LABELS.get(subtype, ())
        terms = tuple(dict.fromkeys((subtype, *rule.include, *labels)))[:8]
        constraints.append(SemanticItemConstraint(
            slot=slot,
            source_text=_grounded_source_text(request, (*rule.include, *labels)),
            include_any=list(terms),
            exclude_any=[],
        ))
    if is_one_piece_mini_length_request(request):
        constraints = [
            constraint for constraint in constraints
            if not (
                constraint.slot == "bottom"
                and normalize_evidence(constraint.source_text) in {"迷你裙", "mini skirt", "miniskirt"}
            )
        ]
    unique: dict[tuple[str, tuple[str, ...]], SemanticItemConstraint] = {}
    for constraint in constraints:
        key = (
            constraint.slot,
            tuple(sorted(normalize_evidence(term) for term in constraint.include_any)),
        )
        unique[key] = constraint
    return list(unique.values())


def explicit_material_fit_goals(request: str) -> list[SemanticFitGoal]:
    """Recover explicit observable materials omitted by semantic routing.

    Detached material words describe the requested outfit but cannot safely be
    bound to one inventory slot. Preserve them as outfit-level assessment goals
    so generation and Critic review cannot silently drop the requirement.
    """

    goals: list[SemanticFitGoal] = []
    for label, _retrieval_terms, terms in _EXPLICIT_MATERIAL_TERMS:
        source_text = ""
        for term in terms:
            left = r"(?<![a-z0-9])" if term[0].isascii() else ""
            right = r"(?![a-z0-9])" if term[-1].isascii() else ""
            for match in re.finditer(left + re.escape(term) + right, request, re.IGNORECASE):
                prefix = request[max(0, match.start() - 16):match.start()]
                if not _NEGATED_ATTRIBUTE_PREFIX.search(prefix):
                    source_text = match.group(0)
                    break
            if source_text:
                break
        if source_text:
            goals.append(SemanticFitGoal(
                slot="outfit",
                source_text=source_text,
                goal=f"整体搭配应明显体现{label}",
                priority="required",
                evidence_basis="visible_assessment",
            ))
    return goals[:8]


def _positive_source_match(request: str, terms: tuple[str, ...]) -> str:
    for term in terms:
        left = r"(?<![a-z0-9])" if term[0].isascii() else ""
        right = r"(?![a-z0-9])" if term[-1].isascii() else ""
        for match in re.finditer(left + re.escape(term) + right, request, re.IGNORECASE):
            prefix = request[max(0, match.start() - 16):match.start()]
            if not _NEGATED_ATTRIBUTE_PREFIX.search(prefix):
                return match.group(0)
    return ""


def is_one_piece_mini_length_request(request: str) -> bool:
    """Disambiguate a mini hem-length phrase from a second skirt item."""

    return bool(
        re.search(r"迷你裙长|mini(?:-|\s)?length", request, re.IGNORECASE)
        and re.search(r"连衣裙|dress", request, re.IGNORECASE)
    )


def explicit_visible_fit_goals(request: str) -> list[SemanticFitGoal]:
    """Recover literal visible requirements that semantic routing may omit."""

    goals: list[SemanticFitGoal] = []
    if is_one_piece_mini_length_request(request):
        match = re.search(r"迷你裙长|mini(?:-|\s)?length", request, re.IGNORECASE)
        goals.append(SemanticFitGoal(
            slot="one_piece",
            source_text=match.group(0) if match else "迷你裙长",
            goal="连衣裙应为迷你长度",
            priority="required",
            evidence_basis="visible_assessment",
        ))
    else:
        source = _positive_source_match(request, ("长款", "maxi", "full length"))
        if source and re.search(r"连衣裙|连体裤|dress|jumpsuit", request, re.IGNORECASE):
            goals.append(SemanticFitGoal(
                slot="one_piece",
                source_text=source,
                goal="连体单品应为长款",
                priority="required",
                evidence_basis="visible_assessment",
            ))
    high_waist = _positive_source_match(request, ("高腰", "high-waist", "high waisted", "high waist"))
    if high_waist and re.search(r"短裤|长裤|裤|半身裙|shorts|trousers|pants|skirt", request, re.IGNORECASE):
        goals.append(SemanticFitGoal(
            slot="bottom",
            source_text=high_waist,
            goal="下装应为高腰版型",
            priority="required",
            evidence_basis="visible_assessment",
        ))
    for _label, goal, aliases, _retrieval_terms in _EXPLICIT_VISIBLE_GOALS:
        source = _positive_source_match(request, aliases)
        if source:
            goals.append(SemanticFitGoal(
                slot="outfit",
                source_text=source,
                goal=goal,
                priority="required",
                evidence_basis="visible_assessment",
            ))
    return goals[:8]


def observable_material_retrieval_terms(value: Any) -> tuple[str, ...]:
    """Map a router-owned visible material goal to stable catalog query terms."""

    basis = (
        str(value.get("evidence_basis") or "")
        if isinstance(value, dict)
        else str(getattr(value, "evidence_basis", "") or "")
    )
    if basis != "visible_assessment":
        return ()
    source = value.get("source_text", "") if isinstance(value, dict) else getattr(value, "source_text", "")
    goal = value.get("goal", "") if isinstance(value, dict) else getattr(value, "goal", "")
    text = normalize_evidence(f"{source} {goal}")
    retrieval_terms = [
        stable_terms
        for _label, stable_terms, aliases in _EXPLICIT_MATERIAL_TERMS
        if any(_matches(alias, text) for alias in aliases)
    ]
    return tuple(dict.fromkeys(retrieval_terms))


def visible_assessment_retrieval_terms(value: Any) -> tuple[str, ...]:
    """Map frozen, visible semantic goals to stable catalog vocabulary."""

    basis = (
        str(value.get("evidence_basis") or "")
        if isinstance(value, dict)
        else str(getattr(value, "evidence_basis", "") or "")
    )
    if basis != "visible_assessment":
        return ()
    source = value.get("source_text", "") if isinstance(value, dict) else getattr(value, "source_text", "")
    goal = value.get("goal", "") if isinstance(value, dict) else getattr(value, "goal", "")
    text = normalize_evidence(f"{source} {goal}")
    values: list[str] = []
    for _label, _goal, aliases, retrieval_terms in _EXPLICIT_VISIBLE_GOALS:
        if any(_matches(alias, text) for alias in aliases):
            values.extend(retrieval_terms)
    if any(_matches(term, text) for term in ("高腰", "high waist", "high waisted")):
        values.extend(("high waist", "high-waisted"))
    if any(_matches(term, text) for term in ("迷你裙长", "mini length", "迷你长度")):
        values.extend(("mini", "short"))
    if any(_matches(term, text) for term in ("长款", "maxi", "full length")):
        values.extend(("long", "maxi"))
    return tuple(dict.fromkeys(values))


def _category_terms(slot: str) -> set[str]:
    terms: set[str] = set()
    for item_type, labels in CATEGORY_LABELS.items():
        if infer_slot(item_type) == slot:
            terms.update(normalize_evidence(value) for value in (item_type, *labels))
    for subtype, rule in SUBTYPE_RULES.items():
        if any(infer_slot(item_type) == slot for item_type in rule.item_types):
            terms.add(normalize_evidence(subtype))
            terms.update(normalize_evidence(value) for value in rule.include)
            terms.update(normalize_evidence(value) for value in SUBTYPE_LABELS.get(subtype, ()))
    return terms


def is_hard_inventory_constraint(value: Any) -> bool:
    """Whether absence of matching inventory is genuinely terminal."""

    constraint = (
        value if isinstance(value, SemanticItemConstraint)
        else SemanticItemConstraint.model_validate(value)
    )
    if constraint.exclude_any:
        return True
    if _EXPLICIT_MUST_MARKERS.search(constraint.source_text):
        return True
    vocabulary = _category_terms(constraint.slot)
    normalized_terms = {
        normalize_evidence(term) for term in constraint.include_any
    }
    if normalized_terms.intersection(vocabulary):
        return True
    return not normalized_terms or not normalized_terms <= _RELAXABLE_VISUAL_TERMS


def resolve_inventory_constraints(
    items: list[Any], constraints: list[Any] | None,
) -> tuple[list[SemanticItemConstraint], list[SemanticItemConstraint], list[str]]:
    """Keep satisfiable attributes hard without turning sparse evidence terminal.

    Explicit categories and exclusions are always hard. Positive visual
    attributes remain hard when the inventory can satisfy them jointly; the
    largest jointly satisfiable subset is kept and the rest are reported as
    relaxed requirements.
    """

    parsed = parse_item_constraints(constraints)
    hard = [constraint for constraint in parsed if is_hard_inventory_constraint(constraint)]
    soft = [constraint for constraint in parsed if constraint not in hard]
    hard_issues = semantic_constraint_issues(items, hard, inventory=True)
    if hard_issues:
        return hard, soft, hard_issues

    active = list(hard)
    relaxed: list[SemanticItemConstraint] = []
    for slot in dict.fromkeys(constraint.slot for constraint in soft):
        slot_soft = [constraint for constraint in soft if constraint.slot == slot]
        slot_items = [
            item for item in items
            if infer_slot(str(getattr(item, "item_type", ""))) == slot
        ]
        slot_hard = [constraint for constraint in hard if constraint.slot == slot]
        selected: tuple[SemanticItemConstraint, ...] = ()
        for size in range(len(slot_soft), -1, -1):
            selected = next((
                subset for subset in combinations(slot_soft, size)
                if any(item_satisfies_constraints(item, [*slot_hard, *subset]) for item in slot_items)
            ), ())
            if selected or size == 0:
                break
        active.extend(selected)
        relaxed.extend(constraint for constraint in slot_soft if constraint not in selected)
    return active, relaxed, []


def _matches(term: str, text: str) -> bool:
    term = normalize_evidence(term)
    if not term:
        return False
    # Literal bounded matching avoids accepting "training" inside "untraining".
    left = r"(?<![a-z0-9])" if term[0].isascii() and term[0].isalnum() else ""
    right = r"(?![a-z0-9])" if term[-1].isascii() and term[-1].isalnum() else ""
    for match in re.finditer(left + re.escape(term) + right, text):
        # Negated metadata is not evidence that an item has the feature.
        prefix = text[max(0, match.start() - 24):match.start()]
        if re.search(r"(?:\b(?:not|non|no|without)\s+|不|非|无|没有)$", prefix):
            continue
        return True
    return False


def matches_evidence_term(term: str, text: str) -> bool:
    """Public bounded matcher shared by deterministic evidence consumers."""
    return _matches(term, normalize_evidence(text))


def matches_product_evidence_term(term: str, text: str) -> bool:
    """Match catalog performance evidence while rejecting ambiguous particles."""

    normalized_term = normalize_evidence(term)
    normalized_text = normalize_evidence(text)
    if normalized_term == "down":
        # ``turn-down collar`` and ``button-down`` describe construction, not
        # insulating fill. Accept only material/product contexts.
        return bool(re.search(
            r"(?:\b(?:goose|duck|feather|filled|fill|insulated|insulation|premium|responsible)\s+down\b"
            r"|\bdown\s+(?:fill|filled|jacket|coat|parka|puffer|insulation|lining|vest)\b"
            r"|\b\d{2,3}%\s+down\b)",
            normalized_text,
        ))
    return _matches(normalized_term, normalized_text)


def constraint_source_anchors_slot(value: Any) -> bool:
    """Require a literal garment anchor before an attribute becomes a hard filter.

    A detached descriptor such as ``灰色`` in a comma-separated style brief is
    useful retrieval context, but it does not prove that the user assigned the
    color to a particular garment.  A phrase such as ``灰色连衣裙`` or
    ``Wellington boots`` is self-contained and can safely become a slot-level
    inventory predicate.
    """

    constraint = (
        value
        if isinstance(value, SemanticItemConstraint)
        else SemanticItemConstraint.model_validate(value)
    )
    source = normalize_evidence(constraint.source_text)
    markers = set(_SLOT_LABELS.get(constraint.slot, "").split())
    markers.update(_SLOT_SOURCE_ANCHORS.get(constraint.slot, ()))
    for item_type, labels in CATEGORY_LABELS.items():
        if infer_slot(item_type) == constraint.slot:
            markers.update(labels)
            markers.add(item_type)
    for subtype, rule in SUBTYPE_RULES.items():
        if any(infer_slot(item_type) == constraint.slot for item_type in rule.item_types):
            markers.update(SUBTYPE_LABELS.get(subtype, ()))
            markers.add(subtype)
    return any(_matches(marker, source) for marker in markers if marker)


def product_verification_terms(goal: Any) -> tuple[str, ...]:
    """Expand an LLM-selected capability into a stable catalog vocabulary."""

    if isinstance(goal, dict):
        capability = str(goal.get("capability") or "other")
        explicit = goal.get("verification_terms") or ()
    else:
        capability = str(getattr(goal, "capability", "other") or "other")
        explicit = getattr(goal, "verification_terms", ()) or ()
    values = [*explicit, *_CAPABILITY_EVIDENCE_TERMS.get(capability, ())]
    deduplicated: list[str] = []
    seen: set[str] = set()
    for value in values:
        term = " ".join(str(value).strip().split())
        normalized = normalize_evidence(term)
        if term and normalized not in seen:
            seen.add(normalized)
            deduplicated.append(term[:80])
    return tuple(deduplicated)


def product_evidence_terms_sufficient(goal: Any, matched_terms: list[str] | tuple[str, ...]) -> bool:
    """Apply capability-specific evidence strength without reinterpreting intent."""

    normalized = {normalize_evidence(term) for term in matched_terms if normalize_evidence(term)}
    if not normalized:
        return False
    capability = str(
        goal.get("capability") if isinstance(goal, dict) else getattr(goal, "capability", "other")
    )
    source_text = str(
        goal.get("source_text", "") if isinstance(goal, dict) else getattr(goal, "source_text", "")
    )
    goal_text = str(goal.get("goal", "") if isinstance(goal, dict) else getattr(goal, "goal", ""))
    request_fragment = normalize_evidence(f"{source_text} {goal_text}")
    if capability != "comfort" or not any(
        normalize_evidence(marker) in request_fragment for marker in _STANDING_COMFORT_MARKERS
    ):
        return True
    # A catalog statement that explicitly claims suitability for prolonged
    # standing is direct product evidence. Component-level comfort terms still
    # require multiple independent concepts below; visual appearance never
    # reaches this function.
    standing_claims = {
        normalize_evidence(marker) for marker in _STANDING_COMFORT_MARKERS
    }
    if normalized & standing_claims:
        return True
    covered_concepts = sum(bool(normalized & concept) for concept in _STRONG_COMFORT_EVIDENCE_CONCEPTS)
    return covered_concepts >= 2


def semantic_capability_covers_feature(
    feature: str,
    fit_goals: list[Any] | tuple[Any, ...] | None,
) -> bool:
    """Prevent raw-text legacy gates from overriding the routed TaskSpec."""

    target = str(feature or "").strip()
    for value in fit_goals or ():
        try:
            goal = value if isinstance(value, SemanticFitGoal) else SemanticFitGoal.model_validate(value)
        except (TypeError, ValueError):
            continue
        if goal.priority != "required":
            continue
        if target in _CAPABILITY_LEGACY_FEATURES.get(goal.capability, frozenset()):
            return True
    return False


def _item_text(item: Any) -> str:
    # Only supplied catalog/visible facts, not model-generated outfit reasons.
    item_type = str(getattr(item, "item_type", "") or "").strip().lower()
    slot = infer_slot(item_type)
    # Bilingual category names describe verified types; they do not parse the
    # request or infer performance/style from a brand or an image.
    category_labels = CATEGORY_LABELS.get(item_type, ())
    return normalize_evidence(" ".join([
        item_type, slot, _SLOT_LABELS.get(slot, ""), *category_labels,
        str(getattr(item, "name", "") or ""),
        str(getattr(item, "description", "") or ""),
        str(getattr(item, "color", "") or ""),
        *[str(value) for value in getattr(item, "features", None) or []],
    ]))


def item_satisfies_constraints(item: Any, constraints: list[Any] | None) -> bool:
    slot = infer_slot(str(getattr(item, "item_type", "")))
    text = _item_text(item)
    for constraint in parse_item_constraints(constraints):
        if constraint.slot != slot:
            continue
        if any(_matches(term, text) for term in constraint.exclude_any):
            return False
        # An exact grounded request phrase present in catalog facts is stronger
        # evidence than a provider-generated synonym. This also covers Chinese
        # modifier insertion such as ``白色挺括衬衫`` versus ``白色衬衫``.
        include_terms = [*constraint.include_any, constraint.source_text]
        if constraint.include_any and not any(_matches(term, text) for term in include_terms):
            return False
    return True


def semantic_constraint_issues(
    items: list[Any], constraints: list[Any] | None, *, inventory: bool = False,
    slot_choices: list[Any] | None = None, required_slots: list[str] | None = None,
) -> list[str]:
    parsed = parse_item_constraints(constraints)
    conditional = {slot for choice in slot_choices or []
                   for slot in (choice.slots if isinstance(choice, SemanticSlotChoice) else choice["slots"])}
    conditional.difference_update(required_slots or [])
    issues: list[str] = []
    for constraint in parsed:
        slot_items = [item for item in items if infer_slot(str(getattr(item, "item_type", ""))) == constraint.slot]
        if constraint.slot in conditional and not any(item_satisfies_constraints(item, parsed) for item in slot_items):
            # Unchosen OR options are not mandatory; selected conflicting
            # options remain invalid below, and group presence is checked once.
            if inventory or not slot_items:
                continue
        if constraint.include_any and not any(
            item_satisfies_constraints(item, parsed) for item in slot_items
        ):
            issues.append(f"缺少符合明确要求的 {constraint.slot} 证据：{constraint.source_text}")
        if not inventory and constraint.exclude_any and any(
            any(_matches(term, _item_text(item)) for term in constraint.exclude_any)
            for item in slot_items
        ):
            issues.append(f"{constraint.slot} 与明确禁止要求冲突：{constraint.source_text}")
    return list(dict.fromkeys(issues))


def product_verification_issues(
    items: list[Any], goals: list[Any] | None,
) -> list[str]:
    """Require catalog evidence for required non-visual performance goals."""
    parsed = [
        goal if isinstance(goal, SemanticFitGoal) else SemanticFitGoal.model_validate(goal)
        for goal in goals or []
    ]
    issues: list[str] = []
    for goal in parsed:
        if goal.priority != "required" or goal.evidence_basis != "product_verification":
            continue
        candidates = [
            item for item in items
            if infer_slot(str(getattr(item, "item_type", ""))) == goal.slot
        ]
        terms = product_verification_terms(goal)
        if not terms:
            issues.append(f"缺少功能要求的商品验证词：{goal.source_text}")
            continue
        has_evidence = False
        for item in candidates:
            sources = getattr(item, "feature_sources", None) or {}
            catalog_features = (
                sources.get("catalog", [])
                if isinstance(sources, dict) and sources
                else getattr(item, "features", None) or []
            )
            text = normalize_evidence(" ".join([
                str(getattr(item, "item_type", "") or ""),
                str(getattr(item, "name", "") or ""),
                str(getattr(item, "description", "") or ""),
                *[str(value) for value in catalog_features],
            ]))
            matched_terms = [term for term in terms if matches_product_evidence_term(term, text)
                             and not any(normalize_evidence(prefix + term) in text
                                         for prefix in ("不适合", "不宜", "不能", "不建议", "不支持", "不适宜"))]
            if product_evidence_terms_sufficient(goal, matched_terms):
                has_evidence = True
                break
        if not has_evidence:
            issues.append(f"衣柜缺少可验证的功能证据：{goal.source_text}")
    return list(dict.fromkeys(issues))


__all__ = ["SemanticItemConstraint", "SemanticFitGoal", "SemanticSlotChoice",
           "constraint_source_anchors_slot",
           "explicit_category_constraints", "explicit_visible_fit_goals",
           "is_hard_inventory_constraint", "is_one_piece_mini_length_request",
           "item_satisfies_constraints", "matches_evidence_term", "matches_product_evidence_term",
           "normalize_evidence", "parse_item_constraints", "product_evidence_terms_sufficient",
           "product_verification_terms",
           "product_verification_issues", "semantic_capability_covers_feature",
           "resolve_inventory_constraints", "semantic_constraint_issues", "slot_choice_issues",
           "visible_assessment_retrieval_terms"]
