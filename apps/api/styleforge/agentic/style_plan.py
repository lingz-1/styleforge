"""Immutable style directions shared by retrieval and the current Stylist."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class LookBrief(BaseModel):
    """One independently retrievable direction, not a pre-composed outfit."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    brief_id: str = Field(min_length=1, max_length=32)
    title: str = Field(min_length=1, max_length=80)
    style_goal: str = Field(min_length=1, max_length=180)
    color_direction: str = Field(default="", max_length=120)
    silhouette_direction: str = Field(default="", max_length=120)
    retrieval_query: str = Field(min_length=1, max_length=240)
    avoid: list[str] = Field(default_factory=list, max_length=5)

    @model_validator(mode="before")
    @classmethod
    def _normalize_provider_aliases(cls, value: Any) -> Any:
        """Accept a small, unambiguous protocol alias set from JSON models."""

        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        aliases = {
            "name": "title",
            "color_palette": "color_direction",
            "silhouette": "silhouette_direction",
            "query": "retrieval_query",
        }
        for alias, canonical in aliases.items():
            if alias in normalized and canonical not in normalized:
                normalized[canonical] = normalized.pop(alias)
        avoid = normalized.get("avoid")
        if isinstance(avoid, str):
            normalized["avoid"] = [avoid] if avoid.strip() else []
        return normalized


class StylePlan(BaseModel):
    """Director output frozen before retrieval and outfit composition."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    goal: str = Field(min_length=1, max_length=300)
    look_briefs: list[LookBrief] = Field(min_length=3, max_length=3)

    @model_validator(mode="after")
    def _unique_briefs(self) -> "StylePlan":
        ids = [brief.brief_id for brief in self.look_briefs]
        if len(set(ids)) != len(ids):
            raise ValueError("look brief ids must be unique")
        queries = [brief.retrieval_query.casefold() for brief in self.look_briefs]
        if len(set(queries)) != len(queries):
            raise ValueError("look brief retrieval queries must be distinct")
        return self


def style_plan_from_route(extracted: dict[str, Any], *, request: str) -> StylePlan:
    """Load the Director plan, retaining compatibility with older route data."""

    payload = extracted.get("style_plan")
    if isinstance(payload, dict):
        return StylePlan.model_validate(payload)

    goal = str((extracted.get("task_spec") or {}).get("goal") or request).strip()
    query = str(extracted.get("retrieval_query") or goal or request).strip()
    axes = (
        ("look-1", "协调主方案", "balanced coherent", "harmonious palette", "balanced proportion"),
        ("look-2", "利落变化", "polished structured", "controlled contrast", "clean structured silhouette"),
        ("look-3", "轻松变化", "relaxed expressive", "fresh accent color", "relaxed layered silhouette"),
    )
    return StylePlan(
        goal=goal or request,
        look_briefs=[
            LookBrief(
                brief_id=brief_id,
                title=title,
                style_goal=f"{goal or request}；{style_goal}",
                color_direction=color,
                silhouette_direction=silhouette,
                retrieval_query=f"{query} {style_goal}",
            )
            for brief_id, title, style_goal, color, silhouette in axes
        ],
    )


__all__ = ["LookBrief", "StylePlan", "style_plan_from_route"]
