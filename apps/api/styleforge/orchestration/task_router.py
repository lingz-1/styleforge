"""Shared task-routing contracts.

Routing decisions are produced exclusively by LlmTaskRouter. This module
contains only the stable task vocabulary and an explicit route constructor for
internal callers that already know the task type.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class TaskType(str, Enum):
    OUTFIT_RECOMMEND = "outfit_recommend"
    OUTFIT_MODIFY = "outfit_modify"
    STYLE_ADVICE = "style_advice"
    ITEM_ADVICE = "item_advice"
    WARDROBE_COMPATIBILITY = "wardrobe_compatibility"
    WARDROBE_GAP = "wardrobe_gap"


TASK_SUBGRAPHS: dict[TaskType, str] = {
    TaskType.OUTFIT_RECOMMEND: "outfit_recommend_subgraph",
    TaskType.OUTFIT_MODIFY: "outfit_modify_subgraph",
    TaskType.STYLE_ADVICE: "style_advice_subgraph",
    TaskType.ITEM_ADVICE: "item_advice_subgraph",
    TaskType.WARDROBE_COMPATIBILITY: "wardrobe_compatibility_subgraph",
    TaskType.WARDROBE_GAP: "wardrobe_gap_subgraph",
}


TASK_CAPABILITIES: dict[TaskType, tuple[str, ...]] = {
    TaskType.OUTFIT_RECOMMEND: (
        "semantic_retrieval", "wardrobe_retrieval", "outfit_composition",
        "outfit_validation", "outfit_critique",
    ),
    TaskType.OUTFIT_MODIFY: (
        "modification_parser", "wardrobe_retrieval", "outfit_composition",
        "locked_item_validation", "outfit_critique",
    ),
    TaskType.STYLE_ADVICE: (
        "semantic_retrieval", "style_knowledge", "optional_wardrobe_retrieval",
    ),
    TaskType.ITEM_ADVICE: (
        "semantic_retrieval", "item_knowledge", "wardrobe_retrieval",
        "outfit_composition",
    ),
    TaskType.WARDROBE_COMPATIBILITY: (
        "item_attribute_extraction", "wardrobe_retrieval", "outfit_composition",
        "outfit_critique", "compatibility_report",
    ),
    TaskType.WARDROBE_GAP: (
        "wardrobe_analysis", "gap_detection", "gap_recommendation",
    ),
}


@dataclass(frozen=True, slots=True)
class TaskRoute:
    task_type: TaskType
    subgraph: str
    confidence: float
    reason: str
    required_capabilities: tuple[str, ...]
    extracted: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["task_type"] = self.task_type.value
        payload["required_capabilities"] = list(self.required_capabilities)
        return payload


def build_task_route(
    task_type: TaskType | str,
    *,
    reason: str = "explicit_task_type",
    confidence: float = 1.0,
    extracted: dict[str, Any] | None = None,
) -> TaskRoute:
    """Construct a route only when the task type is already authoritative."""

    resolved = TaskType(task_type)
    return TaskRoute(
        task_type=resolved,
        subgraph=TASK_SUBGRAPHS[resolved],
        confidence=confidence,
        reason=reason,
        required_capabilities=TASK_CAPABILITIES[resolved],
        extracted=dict(extracted or {}),
    )
