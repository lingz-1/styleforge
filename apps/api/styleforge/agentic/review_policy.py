"""Keep protocol validity, constraint evidence and aesthetic quality separate."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from styleforge.core.rubric import aggregate_score
from styleforge.models.agentic_contract import ReviewResult


QUALITY_GATE_DIMENSIONS = (
    "request_relevance", "request_specificity", "outfit_coordination", "wearability",
)
QUALITY_GATE_FLOORS = {
    "request_relevance": 7,
    "request_specificity": 7,
    "outfit_coordination": 7,
    "wearability": 7,
}


class ReviewAssessment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    protocol_status: Literal["valid", "invalid"] = "valid"
    constraint_status: Literal["satisfied", "violated", "unknown"] = "unknown"
    quality_status: Literal["acceptable", "needs_improvement", "unreviewed"] = "unreviewed"
    next_action: Literal["accept", "revise", "gather_evidence", "repair_review"]


def apply_quality_policy(review: ReviewResult) -> ReviewResult:
    """Never rewrite a model's numeric scores or force its rejection to pass.

    Freshness contributes to ranking; it is not a universal veto. Explicit
    creative requirements are still checked as user constraints by the Critic.
    """
    scores = review.dimension_scores
    if review.approved and (
        scores is None
        or any(getattr(scores, key) < QUALITY_GATE_FLOORS[key] for key in QUALITY_GATE_DIMENSIONS)
    ):
        return review.model_copy(update={
            "approved": False,
            "issues": [*review.issues, "批准结论与核心质量维度不一致"],
            "feedback": review.feedback or "针对未满足的核心维度做最小修订。",
        })
    return review


def review_assessment(review: ReviewResult, *, protocol_valid: bool = True,
                      contradicted: bool = False, unknown: bool = False,
                      constraints_checked: bool = True) -> ReviewAssessment:
    if not protocol_valid:
        return ReviewAssessment(protocol_status="invalid", next_action="repair_review")
    constraint = "violated" if contradicted else "unknown" if unknown or not constraints_checked else "satisfied"
    return ReviewAssessment(
        constraint_status=constraint,
        quality_status="acceptable" if review.approved else "needs_improvement",
        next_action="revise" if contradicted else "gather_evidence" if unknown else "accept" if review.approved else "revise",
    )


def revision_survivors(reviews: list[ReviewResult], baseline_count: int,
                       weights: dict | None = None, *,
                       assessments: list[dict[str, str]]) -> list[int]:
    """Select within ONE verified cohort; originals precede revisions on ties.

    Callers retain the original pool if protocol verification or the shared
    cohort is missing. This selector never alters raw scores or approvals.
    """
    if (not 0 < baseline_count <= len(reviews) or len(assessments) != len(reviews)
            or any(review.dimension_scores is None for review in reviews)):
        raise ValueError("Revision comparison requires scored originals and alternatives")
    eligible = [index for index in range(len(reviews))
                if index < baseline_count or assessments[index].get("constraint_status") == "satisfied"]
    return sorted(eligible, key=lambda index: (
        assessments[index].get("constraint_status") != "satisfied",
        not reviews[index].approved,
        -aggregate_score(reviews[index].dimension_scores.model_dump(), weights),
        index,
    ))[:baseline_count]
