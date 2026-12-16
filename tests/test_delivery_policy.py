from styleforge.services.delivery_policy import (
    classify_outfit_delivery,
)


def test_strict_candidate_is_deliverable() -> None:
    decision = classify_outfit_delivery(
        acceptance_status="STAGED", hard_valid=True, score=61,
    )
    assert decision.tier == "strict_pass"
    assert decision.deliverable is True


def test_constraint_safe_candidate_can_be_delivered_below_strict_quality() -> None:
    decision = classify_outfit_delivery(
        acceptance_status="DEGRADED_ACCEPTED", hard_valid=True, score=45,
    )
    assert decision.tier == "degraded_usable"
    assert decision.deliverable is True


def test_low_dimension_does_not_block_delivery() -> None:
    decision = classify_outfit_delivery(
        acceptance_status="DEGRADED_ACCEPTED",
        hard_valid=True,
        score=55.5,
        dimension_scores={
            "request_relevance": 6,
            "request_specificity": 5,
            "outfit_coordination": 5,
            "wearability": 6,
        },
    )

    assert decision.deliverable is True


def test_modify_scores_are_advisory() -> None:
    decision = classify_outfit_delivery(
        acceptance_status="DEGRADED_ACCEPTED",
        hard_valid=True,
        score=55.5,
        dimension_scores={
            "request_relevance": 5,
            "request_specificity": 5,
            "outfit_coordination": 5,
            "wearability": 5,
        },
    )

    assert decision.deliverable is True
    assert decision.tier == "degraded_usable"


def test_only_hard_invalid_or_unknown_status_is_blocked() -> None:
    assert classify_outfit_delivery(
        acceptance_status="DEGRADED_ACCEPTED", hard_valid=False, score=80,
    ).deliverable is False
    assert classify_outfit_delivery(
        acceptance_status="DEGRADED_ACCEPTED", hard_valid=True, score=0,
    ).deliverable is True
    assert classify_outfit_delivery(acceptance_status="UNKNOWN", hard_valid=True).deliverable is False
