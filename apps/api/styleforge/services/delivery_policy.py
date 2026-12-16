"""Product delivery policy kept separate from strict quality evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final, Literal, Mapping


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
    score: float | int | None = None,
    dimension_scores: Mapping[str, Any] | None = None,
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
    return DeliveryDecision(tier="degraded_usable", deliverable=True)
