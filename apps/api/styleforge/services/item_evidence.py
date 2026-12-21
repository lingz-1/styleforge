"""One provenance-aware fact projection shared by runtime and evaluation."""

from __future__ import annotations

from typing import Any


def feature_sources(item: Any) -> dict[str, list[str]]:
    """Legacy records have catalog features; enriched records retain sources."""
    sources = getattr(item, "feature_sources", None)
    if isinstance(sources, dict) and sources:
        return {
            key: [str(value) for value in sources.get(key, [])]
            for key in ("catalog", "visual", "visual_hints")
        }
    return {
        "catalog": [str(value) for value in getattr(item, "features", ())],
        "visual": [],
        "visual_hints": [],
    }


def feature_evidence_text(item: Any) -> str:
    sources = feature_sources(item)
    return _render_features(*_feature_fields(sources))


def _feature_fields(sources: dict[str, list[str]]) -> tuple[str, str, str]:
    return (
        ",".join(sources["catalog"]) or "-",
        ",".join(sources["visual"]) or "-",
        ",".join(sources["visual_hints"]) or "-",
    )


def _render_features(catalog: str, visual: str, hints: str) -> str:
    return f"catalog_features={catalog};visual_features={visual};visual_hints(非功能证据)={hints}"


def item_fact_fields(item: Any, *, description_limit: int | None = None) -> tuple[str, ...]:
    description = str(getattr(item, "description", "") or "").replace("\n", " ")
    if description_limit is not None:
        description = description[:description_limit]
    visual_description = str(getattr(item, "visual_description", "") or "").replace("\n", " ")
    conflict = bool(getattr(item, "color_conflict", False))
    if conflict:
        visual_description = ""
    if description_limit is not None:
        visual_description = visual_description[:description_limit]
    confidence = getattr(item, "color_confidence", None)
    if confidence is None:
        confidence = getattr(item, "attribute_confidence", None)
    layers = getattr(getattr(item, "structure", None), "allowed_layers", None) or []
    layer_text = ",".join(str(getattr(layer, "value", layer)) for layer in layers)
    features = feature_sources(item)
    return (
        str(item.item_id),
        str(item.item_type),
        str(item.name),
        str(item.color),
        layer_text,
        str(getattr(item, "color_source", "catalog")),
        "true（配色请核对实物）" if conflict else "",
        str(confidence),
        *_feature_fields(features),
        description,
        visual_description,
    )


def render_item_fields(fields: tuple[str, ...]) -> str:
    (
        uid,
        kind,
        name,
        color,
        layer_text,
        source,
        conflict,
        confidence,
        catalog,
        visual,
        hints,
        description,
        visual_description,
    ) = fields
    return (
        f"{uid} | {kind} | {name} | {color} | "
        + (f"allowed_layers={layer_text} | " if layer_text else "")
        + f"color_source={source};"
        + (f"color_conflict={conflict};" if conflict else "")
        + f"color_confidence={confidence} | {_render_features(catalog, visual, hints)} | {description}"
        + (
            f" | visual_description(图像推断，非功能保证)={visual_description}"
            if visual_description
            else ""
        )
    )


def item_fact_text(item: Any, *, description_limit: int | None = None) -> str:
    return render_item_fields(item_fact_fields(item, description_limit=description_limit))
