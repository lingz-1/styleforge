"""Keep protocol validity, constraint evidence and aesthetic quality separate."""

from __future__ import annotations

from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict

from styleforge.core.rubric import aggregate_score
from styleforge.models.agentic_contract import ReviewResult


class ReviewAssessment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    protocol_status: Literal["valid", "invalid"] = "valid"
    constraint_status: Literal["satisfied", "violated", "unknown"] = "unknown"
    quality_status: Literal["acceptable", "needs_improvement", "unreviewed"] = "unreviewed"
    next_action: Literal["accept", "revise", "gather_evidence", "repair_review"]


def review_assessment(review: ReviewResult, *, protocol_valid: bool = True,
                      contradicted: bool = False, unknown: bool = False,
                      constraints_checked: bool = True) -> ReviewAssessment:
    if not protocol_valid:
        return ReviewAssessment(protocol_status="invalid", next_action="repair_review")
    constraint = "violated" if contradicted else "unknown" if unknown or not constraints_checked else "satisfied"
    return ReviewAssessment(
        constraint_status=constraint,
        quality_status="acceptable" if review.approved else "needs_improvement",
        next_action="revise" if contradicted else "gather_evidence" if constraint == "unknown" else "accept" if review.approved else "revise",
    )


def revision_survivors(reviews: list[ReviewResult], baseline_count: int,
                       weights: dict | None = None, *,
                       assessments: list[dict[str, str]],
                       scenarios: list[str] | None = None) -> list[int]:
    """Select within ONE verified cohort; originals precede revisions on ties.

    Callers retain the original pool if protocol verification or the shared
    cohort is missing. This selector never alters raw scores or approvals.
    """
    if (not 0 < baseline_count <= len(reviews) or len(assessments) != len(reviews)
            or any(review.dimension_scores is None for review in reviews)):
        raise ValueError("Revision comparison requires scored originals and alternatives")
    if scenarios is not None and (len(scenarios) != len(reviews) or not all(scenarios)):
        raise ValueError("Each candidate needs its assigned scenario")
    if any(a.get("protocol_status") == "invalid" for a in assessments):
        return list(range(baseline_count))
    eligible = [index for index in range(len(reviews))
                if index < baseline_count or assessments[index].get("constraint_status") == "satisfied"]
    ranked = sorted(eligible, key=lambda index: (
        assessments[index].get("constraint_status") != "satisfied",
        not reviews[index].approved,
        -aggregate_score(reviews[index].dimension_scores.model_dump(), weights),
        index,
    ))
    if scenarios is None:
        return ranked[:baseline_count]
    # A stronger revision may only consume capacity from its own scenario.
    remaining = Counter(scenarios[:baseline_count])
    selected = []
    for index in ranked:
        scene = scenarios[index]
        if remaining[scene]:
            selected.append(index)
            remaining[scene] -= 1
    return selected
