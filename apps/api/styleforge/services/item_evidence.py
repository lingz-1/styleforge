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
    return (
        f"catalog_features={','.join(sources['catalog']) or '-'};"
        f"visual_features={','.join(sources['visual']) or '-'};"
        f"visual_hints(非功能证据)={','.join(sources['visual_hints']) or '-'}"
    )


def item_fact_text(item: Any, *, description_limit: int | None = None) -> str:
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
    return (
        f"{item.item_id} | {item.item_type} | {item.name} | {item.color} | "
        + (f"allowed_layers={layer_text} | " if layer_text else "")
        + f"color_source={getattr(item, 'color_source', 'catalog')};"
        + ("color_conflict=true（配色请核对实物）;" if conflict else "")
        + f"color_confidence={confidence} | {feature_evidence_text(item)} | {description}"
        + (f" | visual_description(图像推断，非功能保证)={visual_description}" if visual_description else "")
    )
