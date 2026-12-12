"""Product delivery policy kept separate from strict quality evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final, Literal, Mapping


DEGRADED_DELIVERY_MIN_SCORE: Final[float] = 45.0
DEGRADED_DELIVERY_DIMENSION_FLOORS: Final[dict[str, float]] = {
    "request_relevance": 6.0,
    "request_specificity": 6.0,
    "outfit_coordination": 5.0,
    "wearability": 6.0,
}
MODIFY_DEGRADED_DELIVERY_DIMENSION_FLOORS: Final[dict[str, float]] = {
    **DEGRADED_DELIVERY_DIMENSION_FLOORS,
    # A physically valid minimal edit can remain useful when a finite wardrobe
    # only weakly expresses the requested nuance. Exact target/preserve semantics
    # are enforced separately as hard constraints before this quality gate.
    "request_relevance": 5.0,
    "request_specificity": 5.0,
    "wearability": 5.0,
}
STRICT_ACCEPTANCE_STATUS: Final[str] = "STAGED"
DEGRADED_ACCEPTANCE_STATUS: Final[str] = "DEGRADED_ACCEPTED"

DeliveryTier = Literal["strict_pass", "degraded_usable", "blocked"]


@dataclass(frozen=True)
class DeliveryDecision:
    tier: DeliveryTier
    deliverable: bool
    reason: str = ""


def classify_outfit_delivery(
    *,
    acceptance_status: str,
    hard_valid: bool,
    score: float | int | None,
    dimension_scores: Mapping[str, Any] | None = None,
    dimension_floors: Mapping[str, float] | None = None,
) -> DeliveryDecision:
    """Classify UI delivery without weakening any hard-constraint gate."""
    if not hard_valid:
        return DeliveryDecision(
            tier="blocked",
            deliverable=False,
            reason="候选未通过衣橱归属、结构或明确约束校验",
        )
    if acceptance_status == STRICT_ACCEPTANCE_STATUS:
        return DeliveryDecision(tier="strict_pass", deliverable=True)
    if acceptance_status != DEGRADED_ACCEPTANCE_STATUS:
        return DeliveryDecision(
            tier="blocked",
            deliverable=False,
            reason="候选没有可识别的验收状态",
        )
    numeric_score = float(score) if isinstance(score, (int, float)) else 0.0
    if numeric_score < DEGRADED_DELIVERY_MIN_SCORE:
        return DeliveryDecision(
            tier="blocked",
            deliverable=False,
            reason=(
                f"候选质量分 {numeric_score:.2f} 低于降级交付门槛 "
                f"{DEGRADED_DELIVERY_MIN_SCORE:.0f}"
            ),
        )
    if dimension_scores:
        floors = dimension_floors or DEGRADED_DELIVERY_DIMENSION_FLOORS
        missed = [
            f"{name}={float(dimension_scores.get(name) or 0):.0f}<{floor:.0f}"
            for name, floor in floors.items()
            if float(dimension_scores.get(name) or 0) < floor
        ]
        if missed:
            return DeliveryDecision(
                tier="blocked",
                deliverable=False,
                reason="降级候选仍未达到核心维度最低线：" + "、".join(missed),
            )
    return DeliveryDecision(tier="degraded_usable", deliverable=True)
