"""Conservative runtime projection of persisted visual catalog attributes."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable


UNKNOWN_COLORS = frozenset({"", "unknown", "未知", "unspecified", "n/a", "none"})
MIN_VISUAL_CONFIDENCE = 0.70
VISIBLE_FIELDS = ("pattern", "fit", "silhouette", "neckline", "collar", "sleeve_length", "length")
VISIBLE_FEATURES = frozenset({
    "pleats", "pleated", "ruffles", "ruffled", "embroidery", "embroidered",
    "sequins", "sequined", "beads", "beaded", "fringe", "fringed", "pockets",
    "buttons", "zipper", "lace", "mesh", "cutout", "cutouts", "distressed",
    "ripped", "ribbed", "quilted", "bow", "belted", "wrap", "straps",
    "striped", "floral", "checkered", "plaid", "polka-dot", "animal-print",
    "open-toe", "closed-toe", "ankle-strap", "buckle", "low-heel", "high-heel",
    "drawstrings", "hood", "belt-loops",
})


@dataclass(frozen=True, slots=True)
class EffectiveCatalogFacts:
    color: str
    color_source: str
    confidence: float
    features: tuple[str, ...]
    attributes: dict[str, Any]
    feature_sources: dict[str, list[str]] = field(default_factory=dict)
    visual_description: str = ""
    color_conflict: bool = False


def normalized_color(value: str) -> str:
    normalized = (value or "").strip().lower().replace("_", "-").replace(" ", "-")
    aliases = {
        "grey": "gray",
        "dark-blue": "navy",
        "light-grey": "gray",
        "off-white": "cream",
        "ivory": "cream",
        "khaki": "tan",
    }
    return aliases.get(normalized, normalized)


def catalog_color_labels(value: str) -> set[str]:
    """Map free-form/multi-color source labels to comparable color tokens."""
    text = re.sub(r"[_/,;+&-]+", " ", (value or "").strip().lower())
    phrases = {
        "light blue": "light-blue",
        "dark blue": "navy",
        "off white": "cream",
        "blush": "pink",
        "rose": "pink",
        "mint": "green",
        "maroon": "burgundy",
        "grey": "gray",
        "ivory": "cream",
        "khaki": "tan",
    }
    labels = {canonical for phrase, canonical in phrases.items() if phrase in text}
    palette = {
        "black", "white", "gray", "navy", "blue", "red", "burgundy", "pink",
        "green", "olive", "yellow", "orange", "purple", "brown", "tan", "beige",
        "cream", "gold", "silver",
    }
    words = set(text.split())
    labels.update(palette & words)
    return {normalized_color(label) for label in labels}


def visual_color_conflict(color: str, visual: dict[str, Any]) -> bool:
    """Only flag disjoint known palettes, not missing or secondary colors."""
    catalog = catalog_color_labels(color)
    colors = visual.get("colors") or []
    if not isinstance(colors, list):
        colors = [colors]
    predicted = catalog_color_labels(" ".join(str(c) for c in [visual.get("primary_color"), *colors] if c))
    return bool(catalog and predicted and catalog.isdisjoint(predicted))


def parse_attributes_json(raw: str | dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _clean_tokens(values: Iterable[Any]) -> list[str]:
    return [
        token
        for value in values
        if (token := str(value or "").strip())
        and token.lower() not in {"unknown", "none", "n/a", "solid"}
    ]


def _visual_payload(attributes: dict[str, Any]) -> tuple[dict[str, Any], float]:
    wrapper = attributes.get("vision_analysis")
    if isinstance(wrapper, dict):
        payload = wrapper.get("attributes")
        if isinstance(payload, dict):
            confidence = payload.get("confidence", wrapper.get("confidence", 0.0))
            try:
                return payload, float(confidence or 0.0)
            except (TypeError, ValueError):
                return payload, 0.0
    # Personal-photo recognition predates the wrapper and stores the structured
    # attributes directly. Supporting it keeps one projection path for both
    # imported public items and user-owned photos.
    if "primary_color" in attributes or "confidence" in attributes:
        try:
            confidence = float(attributes.get("confidence") or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        return attributes, confidence
    return {}, 0.0


def visible_sleeve_length(attributes: dict[str, Any] | None) -> str:
    """Read direct catalog labels or sufficiently confident photo attributes."""
    if not isinstance(attributes, dict):
        return ""
    if "vision_analysis" not in attributes and "confidence" not in attributes:
        return str(attributes.get("sleeve_length") or "").strip().lower()
    visual, confidence = _visual_payload(attributes)
    if not MIN_VISUAL_CONFIDENCE <= confidence <= 1:
        return ""
    return str(visual.get("sleeve_length") or "").strip().lower()


def effective_catalog_facts(
    *,
    color: str,
    features: Iterable[str],
    attributes_json: str | dict[str, Any] | None,
    min_confidence: float = MIN_VISUAL_CONFIDENCE,
) -> EffectiveCatalogFacts:
    """Merge high-confidence visible facts without replacing source labels.

    Dataset metadata remains authoritative. Visual color only fills an empty or
    explicitly unknown source color; visible descriptive tokens enrich feature
    retrieval but never change the canonical garment type.
    """
    attributes = parse_attributes_json(attributes_json)
    visual, confidence = _visual_payload(attributes)
    effective_color = (color or "").strip()
    color_source = "catalog"
    catalog_features = list(dict.fromkeys(_clean_tokens(features)))
    visible_features: list[str] = []
    visual_hints: list[str] = []
    visual_description = ""
    color_conflict = False

    if confidence >= min_confidence:
        # Keep the caption separate from authoritative catalog descriptions.
        # It is useful to generation/retrieval, never proof of hidden function.
        color_conflict = visual_color_conflict(effective_color, visual)
        if not color_conflict:
            visual_description = str(visual.get("description") or "").strip()[:1000]
        predicted_color = str(visual.get("primary_color") or "").strip()
        if effective_color.lower() in UNKNOWN_COLORS and predicted_color.lower() not in UNKNOWN_COLORS:
            effective_color = predicted_color
            color_source = "visual_inference"

        # Only promote directly observable garment properties.  Labels such as
        # formality/style/occasion/season are model judgements, not image facts;
        # promoting them into ``features`` lets an uncertain VLM opinion alter
        # retrieval and deterministic Agent gates as if it were catalog truth.
        visible_features.extend(_clean_tokens(visual.get(field) for field in VISIBLE_FIELDS))
        values = visual.get("features")
        if isinstance(values, list):
            for token in _clean_tokens(values):
                if token.casefold() in VISIBLE_FEATURES:
                    visible_features.append(token)
                else:
                    visual_hints.append(token)

    return EffectiveCatalogFacts(
        color=effective_color,
        color_source=color_source,
        confidence=confidence,
        features=tuple(dict.fromkeys([*catalog_features, *visible_features])),
        attributes=attributes,
        feature_sources={
            "catalog": catalog_features,
            "visual": list(dict.fromkeys(visible_features)),
            "visual_hints": list(dict.fromkeys(visual_hints)),
        },
        visual_description=visual_description,
        color_conflict=color_conflict,
    )
