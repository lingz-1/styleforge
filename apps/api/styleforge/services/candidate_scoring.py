"""One scoring policy for candidate selection and final presentation."""

from __future__ import annotations

from typing import Any

from styleforge.core.rubric import aggregate_score, dimension_keys, normalize_weights


def score_harness_candidate(
    candidate: dict[str, Any],
    evaluation_weights: dict[str, Any] | None,
) -> dict[str, Any]:
    """Aggregate one staged Critic review with an explicit neutral fallback."""
    review = candidate.get("review") or {}
    if hasattr(review, "model_dump"):
        review = review.model_dump(mode="json")
    raw_scores = review.get("dimension_scores") if isinstance(review, dict) else None
    if hasattr(raw_scores, "model_dump"):
        raw_scores = raw_scores.model_dump(mode="json")

    keys = dimension_keys()
    review_source = str(candidate.get("_review_source") or "critic")
    critic_scored = review_source != "neutral_fallback" and isinstance(raw_scores, dict) and all(
        isinstance(raw_scores.get(key), (int, float)) for key in keys
    )
    if critic_scored:
        dimension_scores = {
            key: int(max(1, min(10, round(float(raw_scores[key]))))) for key in keys
        }
        score_source = "stylist" if review_source == "stylist" else "critic"
    else:
        dimension_scores = {key: 5 for key in keys}
        score_source = "neutral_fallback"

    weights = normalize_weights(evaluation_weights)
    score = aggregate_score(dimension_scores, weights)
    score_details: dict[str, Any] = {
        **{key: float(value) for key, value in dimension_scores.items()},
        **{f"weight_{key}": value for key, value in weights.items()},
        "critic_scored": 1.0 if critic_scored else 0.0,
        "degraded": (1.0 if str(candidate.get("status")) == "DEGRADED_ACCEPTED" else 0.0),
    }
    return {
        "score": score,
        "llm_score": score if critic_scored else None,
        "score_details": score_details,
        "dimension_scores": dimension_scores,
        "evaluation_weights": weights,
        "score_source": score_source,
    }

def calibrate_professional_score(
    request: str,
    candidate: dict[str, Any],
    score: dict[str, Any],
) -> dict[str, Any]:
    """Compatibility hook: scene judgments belong to the evidence-aware Critic."""
    return score

def calibrate_context_score(
    request: str,
    candidate: dict[str, Any],
    score: dict[str, Any],
) -> dict[str, Any]:
    """Compatibility hook: never double-discount a reviewed five-dimension score."""
    return score
